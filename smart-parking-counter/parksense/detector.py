"""Explainable parking-bay occupancy detection.

Design summary
--------------
Each enabled bay is evaluated inside an eroded polygon mask.  Three lightweight
evidence sources are fused into a 0..1 occupancy score:

* **Edge density** from Canny edges.  An empty bay has paint lines and texture;
  a vehicle adds body, window and wheel edges.  When an empty-lot baseline
  exists, each bay's edge score is calibrated against its own baseline mean and
  standard deviation instead of a global threshold.
* **Reference difference** against a captured empty-lot image after per-frame
  illumination normalisation.  A fraction of changed pixels is mapped to 0..1.
* **MOG2 foreground ratio** for video, ignoring the shadow pixels OpenCV labels
  as 127.  This is applied as a *boost only*: edge and reference evidence form
  the base score, and high foreground can raise it.  Low foreground never
  counts as proof that a bay is free, because a background model eventually
  absorbs a parked car.  Without a baseline, low foreground therefore leaves
  an edge-rich bay uncertain instead of confidently free.

When edge and reference evidence disagree, the base score is pulled toward 0.5
(uncertain).  Video mode then applies an EMA plus a three-state hysteresis
machine.  Still images use the single-frame score directly and never pretend
temporal smoothing happened.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import cv2
import numpy as np

from .config import (
    BaselineConfig,
    BayBaseline,
    CameraConfig,
    DetectionConfig,
    SmoothingConfig,
    StabilityConfig,
    utc_now,
)
from .geometry import polygon_mask

STATE_OCCUPIED = "occupied"
STATE_FREE = "free"
STATE_UNCERTAIN = "uncertain"
STATES = (STATE_OCCUPIED, STATE_FREE, STATE_UNCERTAIN)


def clip01(value: float) -> float:
    return float(min(1.0, max(0.0, value)))


def norm01(value: float, low: float, high: float) -> float:
    if high <= low:
        return 1.0 if value >= high else 0.0
    return clip01((float(value) - float(low)) / (float(high) - float(low)))


def state_from_score(score: float, detection: DetectionConfig) -> str:
    if score >= detection.occupied_threshold:
        return STATE_OCCUPIED
    if score <= detection.free_threshold:
        return STATE_FREE
    return STATE_UNCERTAIN


def confidence_from_score(score: float, state: str, detection: DetectionConfig) -> float:
    """Map a score and its state to a 0..1 confidence.

    Occupied/free states are always >= 0.5 and grow with margin beyond the
    threshold.  Uncertain is capped below 0.5 so it is never presented as a
    definitive classification.
    """
    occupied = detection.occupied_threshold
    free = detection.free_threshold
    if state == STATE_OCCUPIED:
        return clip01(0.5 + 0.5 * norm01(score, occupied, 1.0))
    if state == STATE_FREE:
        return clip01(0.5 + 0.5 * norm01(free - score, 0.0, free))
    half_band = max(1e-6, (occupied - free) / 2.0)
    center = (occupied + free) / 2.0
    closeness = 1.0 - min(1.0, abs(score - center) / half_band)
    return clip01(0.15 + 0.34 * closeness)


@dataclass
class TemporalResult:
    state: str
    ema: float
    frames_in_state: int
    changed: bool


class TemporalSmoother:
    """EMA + hysteresis state machine for one bay.

    A bay needs ``enter_frames`` high scores to become occupied and
    ``exit_frames`` low scores to become free.  A persistent ambiguous signal
    becomes uncertain after ``uncertain_after`` frames.  Short glitches do not
    flip a committed state.
    """

    def __init__(
        self,
        smoothing: SmoothingConfig,
        occupied_threshold: float,
        free_threshold: float,
    ):
        self.cfg = smoothing
        self.occ_threshold = occupied_threshold
        self.free_threshold = free_threshold
        self.state = STATE_UNCERTAIN
        self.ema: float | None = None
        self.frames_in_state = 0
        self.occ_streak = 0
        self.free_streak = 0
        self.mid_streak = 0

    def _apply(self, new_state: str) -> bool:
        changed = new_state != self.state
        if changed:
            self.state = new_state
            self.frames_in_state = 0
            self.occ_streak = 0
            self.free_streak = 0
            self.mid_streak = 0
        self.frames_in_state += 1
        return changed

    def update(self, score: float) -> TemporalResult:
        alpha = self.cfg.alpha
        self.ema = score if self.ema is None else alpha * score + (1.0 - alpha) * self.ema
        ema = float(self.ema)
        self.occ_streak = self.occ_streak + 1 if ema >= self.occ_threshold else 0
        self.free_streak = self.free_streak + 1 if ema <= self.free_threshold else 0
        self.mid_streak = (
            self.mid_streak + 1
            if self.free_threshold < ema < self.occ_threshold
            else 0
        )

        new_state = self.state
        if self.state == STATE_FREE:
            if self.occ_streak >= self.cfg.enter_frames:
                new_state = STATE_OCCUPIED
            elif self.mid_streak >= self.cfg.uncertain_after:
                new_state = STATE_UNCERTAIN
        elif self.state == STATE_OCCUPIED:
            if self.free_streak >= self.cfg.exit_frames:
                new_state = STATE_FREE
            elif self.mid_streak >= self.cfg.uncertain_after:
                new_state = STATE_UNCERTAIN
        else:  # uncertain
            if self.occ_streak >= self.cfg.enter_frames:
                new_state = STATE_OCCUPIED
            elif self.free_streak >= self.cfg.exit_frames:
                new_state = STATE_FREE

        changed = self._apply(new_state)
        return TemporalResult(self.state, ema, self.frames_in_state, changed)


@dataclass
class StabilityResult:
    stable: bool = True
    shift_px: float = 0.0
    frame_diff: float = 0.0
    blur_variance: float = 0.0
    reason: str | None = None
    motion_detected: bool = False
    blurred: bool = False
    static: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "stable": self.stable,
            "shift_px": round(self.shift_px, 3),
            "frame_diff": round(self.frame_diff, 4),
            "blur_variance": round(self.blur_variance, 2),
            "reason": self.reason,
            "motion_detected": self.motion_detected,
            "blurred": self.blurred,
            "static": self.static,
        }


class StabilityMonitor:
    """Detects camera shake / movement and severe blur between frames."""

    def __init__(self, config: StabilityConfig):
        self.cfg = config
        self._prev: np.ndarray | None = None
        self._window: np.ndarray | None = None
        self.unstable_count = 0

    def reset(self) -> None:
        self._prev = None
        self.unstable_count = 0

    def update(self, gray: np.ndarray, static: bool = False) -> StabilityResult:
        height, width = gray.shape[:2]
        analysis_width = max(40, min(int(self.cfg.analysis_width), width))
        scale = analysis_width / float(width)
        analysis_height = max(30, int(round(height * scale)))
        small = cv2.resize(gray, (analysis_width, analysis_height), interpolation=cv2.INTER_AREA)
        blur_variance = float(cv2.Laplacian(small, cv2.CV_64F).var())
        blurred = self.cfg.blur_min_variance > 0 and blur_variance < self.cfg.blur_min_variance

        shift_px = 0.0
        frame_diff = 0.0
        motion_bad = False
        if not self.cfg.enabled:
            return StabilityResult(
                stable=not blurred,
                blur_variance=blur_variance,
                reason="Frame looks blurred or out of focus" if blurred else None,
                blurred=blurred,
                static=static,
            )

        if self._prev is not None and self._prev.shape == small.shape and not static:
            current = small.astype(np.float32)
            previous = self._prev.astype(np.float32)
            try:
                if self._window is None:
                    self._window = cv2.createHanningWindow(
                        (analysis_width, analysis_height), cv2.CV_32F
                    )
                (dx, dy), _response = cv2.phaseCorrelate(previous, current, self._window)
                shift_px = float(math.hypot(dx, dy))
            except cv2.error:
                shift_px = 0.0
            frame_diff = float(np.mean(np.abs(current - previous)) / 255.0)
            motion_bad = (
                shift_px > self.cfg.max_shift_px or frame_diff > self.cfg.max_frame_diff
            )

        if static:
            self.unstable_count = 0
        elif motion_bad:
            self.unstable_count += 1
        else:
            self.unstable_count = 0

        motion_unstable = (not static) and self.unstable_count >= self.cfg.unstable_frames
        stable = (not motion_unstable) and (not blurred)
        reason = None
        if motion_unstable:
            reason = (
                "Camera movement detected — results are uncertain until the view stabilises"
            )
        elif blurred:
            reason = "Frame looks blurred or out of focus — check focus and clean the lens"
        self._prev = small
        return StabilityResult(
            stable=stable,
            shift_px=shift_px,
            frame_diff=frame_diff,
            blur_variance=blur_variance,
            reason=reason,
            motion_detected=motion_unstable,
            blurred=blurred,
            static=static,
        )


def _central_region_mask(shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    mask = np.zeros((height, width), dtype=np.uint8)
    x0, x1 = int(width * 0.05), max(int(width * 0.95), int(width * 0.05) + 1)
    y0, y1 = int(height * 0.05), max(int(height * 0.95), int(height * 0.05) + 1)
    mask[y0:y1, x0:x1] = 255
    return mask


def _mean_std(gray: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    mean, std = cv2.meanStdDev(gray, mask=mask)
    return float(mean[0][0]), float(std[0][0])


def _edge_densities(
    frame: np.ndarray,
    bays: list,
    detection: DetectionConfig,
) -> dict[str, tuple[float, float, bool]]:
    """Return bay_id -> (edge_density, mask_area, too_small)."""
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (detection.blur_kernel, detection.blur_kernel), 0)
    edges = cv2.Canny(blurred, detection.canny_low, detection.canny_high)
    result: dict[str, tuple[float, float, bool]] = {}
    for bay in bays:
        full = polygon_mask((height, width), bay.polygon, 0)
        eroded = polygon_mask((height, width), bay.polygon, detection.mask_erode_px)
        raw_area = int(cv2.countNonZero(full))
        eroded_area = int(cv2.countNonZero(eroded))
        too_small = raw_area < detection.min_bay_area_px or raw_area == 0
        if eroded_area >= max(1, detection.min_bay_area_px):
            mask, area = eroded, eroded_area
        else:
            mask, area = full, raw_area
        density = (
            float(cv2.countNonZero(cv2.bitwise_and(edges, mask))) / float(area) if area else 0.0
        )
        result[bay.id] = (density, float(area), too_small)
    return result


def compute_baseline_config(
    frame: np.ndarray,
    camera: CameraConfig,
    *,
    path: str | None = None,
    sha256: str | None = None,
) -> BaselineConfig:
    """Compute per-bay edge statistics for an empty-lot reference image."""
    of = camera.detection
    densities = _edge_densities(frame, camera.bays, of)
    stats: dict[str, BayBaseline] = {}
    for bay in camera.bays:
        density, area, too_small = densities[bay.id]
        if too_small:
            stats[bay.id] = BayBaseline(edge_mean=0.0, edge_std=0.005)
        else:
            stats[bay.id] = BayBaseline(
                edge_mean=round(clip01(density), 6),
                edge_std=round(max(0.002, density * 0.25), 6),
            )
    height, width = frame.shape[:2]
    return BaselineConfig(
        path=path,
        captured_at=utc_now(),
        image_size=[int(width), int(height)],
        sha256=sha256,
        bays=stats,
    )


@dataclass
class Evidence:
    edge_density: float = 0.0
    edge_score: float = 0.0
    foreground_ratio: float | None = None
    foreground_score: float | None = None
    reference_ratio: float | None = None
    reference_score: float | None = None
    sources: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BayResult:
    bay_id: str
    name: str
    state: str
    confidence: float
    score: float
    instant_score: float
    raw_state: str
    evidence: Evidence
    reason: str | None = None
    notes: list[str] = field(default_factory=list)
    frames_in_state: int = 1
    since: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.bay_id,
            "name": self.name,
            "state": self.state,
            "confidence": round(float(self.confidence), 4),
            "score": round(float(self.score), 4),
            "instant_score": round(float(self.instant_score), 4),
            "raw_state": self.raw_state,
            "evidence": {
                "edge_density": round(self.evidence.edge_density, 5),
                "edge_score": round(self.evidence.edge_score, 4),
                "foreground_ratio": (
                    None
                    if self.evidence.foreground_ratio is None
                    else round(self.evidence.foreground_ratio, 5)
                ),
                "foreground_score": (
                    None
                    if self.evidence.foreground_score is None
                    else round(self.evidence.foreground_score, 4)
                ),
                "reference_ratio": (
                    None
                    if self.evidence.reference_ratio is None
                    else round(self.evidence.reference_ratio, 5)
                ),
                "reference_score": (
                    None
                    if self.evidence.reference_score is None
                    else round(self.evidence.reference_score, 4)
                ),
                "sources": list(self.evidence.sources),
            },
            "reason": self.reason,
            "notes": list(self.notes),
            "frames_in_state": int(self.frames_in_state),
            "since": self.since,
        }


@dataclass
class FrameResult:
    timestamp: str
    frame_index: int
    mode: str
    bays: list[BayResult]
    occupancy: dict[str, Any]
    stability: StabilityResult
    processing_ms: float
    baseline_used: bool
    smoothing_active: bool
    warmup_remaining: int
    image_size: tuple[int, int]
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "frame_index": self.frame_index,
            "mode": self.mode,
            "bays": [bay.to_dict() for bay in self.bays],
            "occupancy": self.occupancy,
            "stability": self.stability.to_dict(),
            "processing_ms": round(self.processing_ms, 2),
            "baseline_used": self.baseline_used,
            "smoothing_active": self.smoothing_active,
            "warmup_remaining": self.warmup_remaining,
            "image_size": list(self.image_size),
            "notes": list(self.notes),
        }


class OccupancyEngine:
    """Stateful detector for one camera."""

    def __init__(
        self,
        camera: CameraConfig,
        baseline_frame: np.ndarray | None = None,
        mode: Literal["video", "image"] = "video",
    ):
        self.camera = camera
        self.detection = camera.detection
        self.mode = mode
        self.is_video = mode == "video"
        self._baseline_raw: np.ndarray | None = baseline_frame
        self._image_size: tuple[int, int] | None = None
        self._entries: list[dict[str, Any]] = []
        self._baseline_gray_blur: np.ndarray | None = None
        self._baseline_bgr: np.ndarray | None = None
        self._baseline_region_stats: tuple[float, float] | None = None
        self._baseline_edges: np.ndarray | None = None
        self._region_mask: np.ndarray | None = None
        self._mog2: cv2.BackgroundSubtractorMOG2 | None = None
        self._smoothers: dict[str, TemporalSmoother] = {}
        self._warmup_remaining = 0
        self._since: dict[str, str] = {}
        self._last_visible: dict[str, str] = {}
        self._baseline_stats: dict[str, BayBaseline] = {}
        if baseline_frame is not None:
            self._configure(baseline_frame.shape)
        elif mode == "video":
            # Geometry and MOG2 are created on the first frame.
            pass

    # ------------------------------------------------------------------ setup
    @property
    def baseline_used(self) -> bool:
        return self._baseline_gray_blur is not None

    @property
    def image_size(self) -> tuple[int, int] | None:
        return self._image_size

    def _configure(self, shape: tuple[int, ...]) -> None:
        height, width = int(shape[0]), int(shape[1])
        if self._image_size == (width, height):
            return
        self._image_size = (width, height)
        self._region_mask = _central_region_mask((height, width))
        self._entries = []
        for bay in self.camera.bays:
            if not bay.enabled:
                continue
            full = polygon_mask((height, width), bay.polygon, 0)
            eroded = polygon_mask((height, width), bay.polygon, self.detection.mask_erode_px)
            raw_area = int(cv2.countNonZero(full))
            eroded_area = int(cv2.countNonZero(eroded))
            too_small = raw_area < self.detection.min_bay_area_px or raw_area == 0
            if eroded_area >= max(1, self.detection.min_bay_area_px):
                mask, area = eroded, eroded_area
            else:
                mask, area = full, raw_area
            self._entries.append(
                {
                    "bay": bay,
                    "mask": mask,
                    "area": float(area),
                    "too_small": too_small,
                }
            )

        if self._baseline_raw is not None:
            base = self._baseline_raw
            if base.shape[1] != width or base.shape[0] != height:
                base = cv2.resize(base, (width, height), interpolation=cv2.INTER_AREA)
            self._baseline_bgr = base
            base_gray = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
            k = self.detection.blur_kernel
            self._baseline_gray_blur = cv2.GaussianBlur(base_gray, (k, k), 0)
            self._baseline_region_stats = _mean_std(base_gray, self._region_mask)
            self._baseline_edges = cv2.Canny(
                self._baseline_gray_blur, self.detection.canny_low, self.detection.canny_high
            )
            # Always recompute per-bay statistics from the reference image with
            # the current masks and Canny settings.  The values stored in YAML
            # are informational; recomputing here means ROI/setting edits can
            # never leave stale baseline statistics behind.
            configured = self.camera.detection.baseline.bays
            stats: dict[str, BayBaseline] = {}
            for entry in self._entries:
                bay = entry["bay"]
                if entry["area"] > 0 and self._baseline_edges is not None:
                    density = float(
                        cv2.countNonZero(
                            cv2.bitwise_and(self._baseline_edges, entry["mask"])
                        )
                    ) / entry["area"]
                    stats[bay.id] = BayBaseline(
                        edge_mean=density, edge_std=max(0.002, density * 0.25)
                    )
                elif bay.id in configured:
                    stats[bay.id] = configured[bay.id]
            self._baseline_stats = stats
        self.reset()

    def reset(self) -> None:
        """Reset temporal state, foreground model and warm-up counter."""
        self._smoothers = {
            entry["bay"].id: TemporalSmoother(
                self.camera.smoothing,
                self.detection.occupied_threshold,
                self.detection.free_threshold,
            )
            for entry in self._entries
        }
        self._since = {}
        self._last_visible = {}
        self._mog2 = None
        if self.is_video and self._image_size is not None:
            of = self.detection
            self._mog2 = cv2.createBackgroundSubtractorMOG2(
                history=int(of.background_history),
                varThreshold=float(of.background_var_threshold),
                detectShadows=True,
            )
            if self._baseline_bgr is not None:
                # Prime the background model with the empty-lot reference so
                # already-parked vehicles stay foreground.
                for _ in range(30):
                    self._mog2.apply(self._baseline_bgr, learningRate=0.05)
        if not self.is_video:
            self._warmup_remaining = 0
        elif self._baseline_gray_blur is not None:
            self._warmup_remaining = 0
        else:
            self._warmup_remaining = int(self.detection.warmup_frames)

    # ---------------------------------------------------------------- process
    def process(
        self,
        frame: np.ndarray,
        timestamp: str | None = None,
        frame_index: int = 0,
        stability: StabilityResult | None = None,
        smoothing: bool = True,
    ) -> FrameResult:
        started = time.perf_counter()
        timestamp = timestamp or utc_now().isoformat(timespec="milliseconds")
        if stability is None:
            stability = StabilityResult(stable=True, static=not self.is_video)
        if self._image_size is None or (frame.shape[1], frame.shape[0]) != self._image_size:
            self._configure(frame.shape)
        height, width = frame.shape[:2]
        of = self.detection
        k = of.blur_kernel

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (k, k), 0)
        edges = cv2.Canny(blurred, of.canny_low, of.canny_high)

        diff_bin: np.ndarray | None = None
        if self._baseline_gray_blur is not None and self._baseline_region_stats is not None:
            if of.illumination_normalize and self._region_mask is not None:
                cur_mean, cur_std = _mean_std(gray, self._region_mask)
                base_mean, base_std = self._baseline_region_stats
                if cur_std > 1e-3 and base_std > 1e-3:
                    normalized = (gray.astype(np.float32) - cur_mean) * (base_std / cur_std) + base_mean
                    normalized = np.clip(normalized, 0, 255).astype(np.uint8)
                else:
                    normalized = gray
            else:
                normalized = gray
            normalized_blur = cv2.GaussianBlur(normalized, (k, k), 0)
            diff = cv2.absdiff(normalized_blur, self._baseline_gray_blur)
            _, diff_bin = cv2.threshold(diff, of.reference_pixel_threshold, 255, cv2.THRESH_BINARY)

        in_warmup = self.is_video and self._warmup_remaining > 0
        fg_bin: np.ndarray | None = None
        if self.is_video and self._mog2 is not None:
            if in_warmup and self._baseline_gray_blur is None:
                learning_rate = -1.0  # let MOG2 learn the first frames quickly
            else:
                learning_rate = float(of.background_learning_rate)
            fg = self._mog2.apply(frame, learningRate=learning_rate)
            if not in_warmup:
                # 127 marks shadows with detectShadows=True; ignore them.
                fg_bin = fg == 255

        bays: list[BayResult] = []
        for entry in self._entries:
            bay = entry["bay"]
            mask: np.ndarray = entry["mask"]
            area: float = entry["area"]
            too_small: bool = entry["too_small"]
            evidence = Evidence()
            notes: list[str] = []

            if area > 0:
                evidence.edge_density = float(
                    cv2.countNonZero(cv2.bitwise_and(edges, mask))
                ) / area
            stats = self._baseline_stats.get(bay.id)
            if stats is not None:
                threshold = stats.edge_mean + of.edge_baseline_sigma * max(
                    stats.edge_std, of.edge_baseline_floor
                )
                scale = max(
                    of.edge_scale_floor,
                    2.0 * stats.edge_mean,
                    2.0 * of.edge_baseline_sigma * stats.edge_std,
                )
                evidence.edge_score = clip01((evidence.edge_density - threshold) / scale)
            else:
                evidence.edge_score = norm01(evidence.edge_density, of.edge_low, of.edge_high)

            # Static evidence: edge density and (if available) empty-lot
            # reference difference.  Foreground (MOG2) is deliberately applied
            # as a boost only.  A parked car is eventually absorbed into a
            # background model, so "no motion" must never count as proof that
            # a bay is free.
            static_scores: list[float] = []
            static_weights: list[float] = []
            evidence.sources = []
            if of.weight_edge > 0 or (diff_bin is None and of.weight_foreground <= 0):
                static_scores.append(evidence.edge_score)
                static_weights.append(of.weight_edge if of.weight_edge > 0 else 1.0)
                evidence.sources.append("edge")

            if diff_bin is not None and of.weight_reference > 0:
                evidence.reference_ratio = (
                    float(cv2.countNonZero(cv2.bitwise_and(diff_bin, mask))) / area
                    if area
                    else 0.0
                )
                evidence.reference_score = norm01(
                    evidence.reference_ratio, of.reference_low, of.reference_high
                )
                static_scores.append(evidence.reference_score)
                static_weights.append(of.weight_reference)
                evidence.sources.append("reference")

            if not static_scores:
                static_scores.append(evidence.edge_score)
                static_weights.append(1.0)
                evidence.sources.append("edge")

            static_total = sum(static_weights) or 1.0
            base_score = sum(s * w for s, w in zip(static_scores, static_weights, strict=True)) / static_total
            if len(static_scores) > 1:
                spread = max(static_scores) - min(static_scores)
                base_score = 0.5 + (base_score - 0.5) * (1.0 - of.disagreement_penalty * spread)
            base_score = clip01(base_score)
            fused = base_score

            if fg_bin is not None and of.weight_foreground > 0:
                evidence.foreground_ratio = (
                    float(cv2.countNonZero(cv2.bitwise_and(fg_bin.astype(np.uint8) * 255, mask)))
                    / area
                    if area
                    else 0.0
                )
                evidence.foreground_score = norm01(
                    evidence.foreground_ratio, of.foreground_low, of.foreground_high
                )
                # Relative boost strength: with default weights a strong
                # foreground signal can raise an uncertain base score but
                # cannot single-handedly turn zero static evidence into
                # "occupied" unless the user gives foreground more weight.
                boost_scale = min(1.0, of.weight_foreground / max(static_total, 1e-6))
                fused = base_score + (1.0 - base_score) * boost_scale * evidence.foreground_score
                evidence.sources.append("foreground")
            fused = clip01(fused)
            raw_state = state_from_score(fused, of)

            if self.is_video and smoothing:
                temporal = self._smoothers[bay.id].update(fused)
                internal_state = temporal.state
                decision_score = temporal.ema
                frames_in_state = temporal.frames_in_state
            else:
                internal_state = raw_state
                decision_score = fused
                frames_in_state = 1

            visible_state = internal_state
            confidence = confidence_from_score(decision_score, visible_state, of)
            reason: str | None = None

            if too_small:
                visible_state = STATE_UNCERTAIN
                reason = f"Bay area is smaller than min_bay_area_px ({int(area)} px)"
                confidence = min(confidence, 0.2)
            elif in_warmup:
                visible_state = STATE_UNCERTAIN
                reason = "Warming up the background model"
                confidence = min(confidence, 0.2)
            elif not stability.stable:
                visible_state = STATE_UNCERTAIN
                reason = stability.reason or "Camera unstable"
                confidence = min(confidence, 0.25)

            if visible_state != internal_state:
                confidence = confidence_from_score(decision_score, STATE_UNCERTAIN, of)
                if too_small or in_warmup or not stability.stable:
                    confidence = min(confidence, 0.2)

            if not self.baseline_used:
                if evidence.sources == ["edge"]:
                    notes.append("No empty-lot baseline: edge-only evidence (confidence capped)")
                    cap = 0.65
                else:
                    notes.append("No empty-lot baseline: edge + MOG2 evidence (confidence capped)")
                    cap = 0.80
                if visible_state != STATE_UNCERTAIN:
                    confidence = min(confidence, cap)
            if visible_state == STATE_UNCERTAIN and confidence >= 0.5:
                confidence = 0.49

            previous_visible = self._last_visible.get(bay.id)
            if previous_visible != visible_state or bay.id not in self._since:
                self._since[bay.id] = timestamp
            self._last_visible[bay.id] = visible_state

            bays.append(
                BayResult(
                    bay_id=bay.id,
                    name=bay.name,
                    state=visible_state,
                    confidence=clip01(confidence),
                    score=decision_score,
                    instant_score=fused,
                    raw_state=raw_state,
                    evidence=evidence,
                    reason=reason,
                    notes=notes,
                    frames_in_state=frames_in_state,
                    since=self._since.get(bay.id),
                )
            )

        if in_warmup:
            self._warmup_remaining = max(0, self._warmup_remaining - 1)

        occupied = sum(1 for bay in bays if bay.state == STATE_OCCUPIED)
        free = sum(1 for bay in bays if bay.state == STATE_FREE)
        uncertain = sum(1 for bay in bays if bay.state == STATE_UNCERTAIN)
        total = len(bays)
        occupancy = {
            "occupied": occupied,
            "free": free,
            "uncertain": uncertain,
            "total": total,
            "occupancy_pct": round(100.0 * occupied / total, 1) if total else 0.0,
            "decisive_pct": round(100.0 * (occupied + free) / total, 1) if total else 0.0,
        }
        notes: list[str] = []
        if not self._entries:
            notes.append("No enabled bays are configured for this camera.")
        if not self.baseline_used:
            notes.append(
                "No empty-lot baseline is loaded; detection relies on edge and motion evidence."
            )
        if in_warmup:
            notes.append(
                f"Background model warming up ({self._warmup_remaining} frames remaining)."
            )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return FrameResult(
            timestamp=timestamp,
            frame_index=int(frame_index),
            mode=self.mode,
            bays=bays,
            occupancy=occupancy,
            stability=stability,
            processing_ms=elapsed_ms,
            baseline_used=self.baseline_used,
            smoothing_active=bool(self.is_video and smoothing),
            warmup_remaining=int(self._warmup_remaining),
            image_size=(int(width), int(height)),
            notes=notes,
        )
