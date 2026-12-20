"""Configuration dataclasses, YAML loading, CLI overrides, validation.

Every tunable number lives here.  Unknown keys are rejected so typos cannot silently
fall back to defaults.  Threshold defaults are STARTING POINTS chosen on synthetic
sheets; tune them on your own photographed sheets (see README).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import yaml

from .models import ConfigError


@dataclass
class LayoutConfig:
    """Physical sheet design in millimetres.  Used BOTH to print the template and to grade."""
    title: str = "Exam Answer Sheet"
    page_w_mm: float = 210.0
    page_h_mm: float = 297.0
    # corner markers: solid squares; the top-left one is larger so orientation is unambiguous
    marker_mm: float = 8.0
    marker_big_mm: float = 12.0
    marker_inset_mm: float = 12.0        # marker centre distance from the page edges
    bubble_diameter_mm: float = 4.8
    n_questions: int = 40
    n_options: int = 5
    rows_per_block: int = 20
    row_pitch_mm: float = 7.0
    option_pitch_mm: float = 8.0
    questions_left_mm: float = 24.0      # x of the first option bubble of the first block
    questions_top_mm: float = 136.0      # y of the first question row
    right_margin_mm: float = 14.0
    block_pitch_mm: Optional[float] = None   # None = spread blocks evenly
    # student-ID grid (set id_digits to 0 to disable)
    id_digits: int = 8
    id_left_mm: float = 28.0
    id_top_mm: float = 58.0
    id_col_pitch_mm: float = 8.0
    id_row_pitch_mm: float = 7.0


@dataclass
class RectifyConfig:
    work_dpi: int = 150                  # resolution of the rectified sheet
    detect_max_dim: int = 1600           # marker search runs on a downscaled copy
    marker_block_frac: float = 0.10      # adaptive-threshold window as a fraction of image size
    marker_adaptive_c: float = 12.0
    min_side_frac: float = 0.006         # marker side as a fraction of the longer image side
    max_side_frac: float = 0.07
    min_extent: float = 0.85             # contour area / bounding-box area
    min_solidity: float = 0.9
    max_aspect: float = 1.4
    big_marker_ratio_min: float = 1.2    # top-left marker side / the others
    big_marker_ratio_max: float = 2.4
    min_source_px_per_mm: float = 2.5    # below this the photo is rejected as too small
    warn_source_px_per_mm: float = 5.0   # below this a warning is raised
    max_aspect_error: float = 0.2        # detected page aspect vs layout aspect


@dataclass
class BubbleConfig:
    block_mult: float = 3.0              # adaptive window = block_mult x bubble diameter
    adaptive_c: float = 20.0             # ink must be this many grey levels darker than local mean
    inner_frac: float = 0.62             # fill is measured inside this fraction of the radius
    snap_tolerance_frac: float = 0.45    # a printed bubble within this x diameter is "matched"
    min_circularity: float = 0.7
    area_min_frac: float = 0.55          # contour area limits relative to a nominal bubble
    area_max_frac: float = 1.6
    min_matched_frac_warn: float = 0.5   # warn when fewer printed bubbles were matched
    max_shift_frac_warn: float = 0.5     # warn when the grid had to shift more than this x diameter


@dataclass
class GradingConfig:
    mark_threshold: float = 0.45         # fill >= this counts as a mark
    faint_threshold: float = 0.20        # fill >= this (below mark) is a "faint" mark
    ambiguous_ratio: float = 0.6         # 2nd-highest fill / highest above this => ambiguous
    ambiguous_policy: str = "tentative"  # tentative: score the strongest option | zero
    wrong_penalty: float = 0.0           # points subtracted for a wrong (non-blank) answer
    mostly_blank_frac: float = 0.5       # flag sheets where more than this share is blank
    require_student_id: bool = True


@dataclass
class Config:
    layout: LayoutConfig = field(default_factory=LayoutConfig)
    rectify: RectifyConfig = field(default_factory=RectifyConfig)
    bubbles: BubbleConfig = field(default_factory=BubbleConfig)
    grading: GradingConfig = field(default_factory=GradingConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def option_labels(self) -> str:
        return "ABCDEFGHIJ"[: self.layout.n_options]

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "Config":
        data = dict(data or {})
        known = {f.name for f in fields(cls)}
        if set(data) - known:
            raise ConfigError(f"Unknown top-level config key(s): {sorted(set(data) - known)}. "
                              f"Valid: {sorted(known)}.")
        cfg = cls(
            layout=_build(LayoutConfig, data.get("layout"), "layout"),
            rectify=_build(RectifyConfig, data.get("rectify"), "rectify"),
            bubbles=_build(BubbleConfig, data.get("bubbles"), "bubbles"),
            grading=_build(GradingConfig, data.get("grading"), "grading"),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        L, R, B, G = self.layout, self.rectify, self.bubbles, self.grading
        if not (2 <= L.n_options <= 10):
            raise ConfigError("layout.n_options must be between 2 and 10.")
        if L.n_questions < 1 or L.rows_per_block < 1:
            raise ConfigError("layout.n_questions and rows_per_block must be >= 1.")
        if L.id_digits < 0:
            raise ConfigError("layout.id_digits must be >= 0.")
        if L.marker_big_mm <= L.marker_mm:
            raise ConfigError("layout.marker_big_mm must be larger than marker_mm (it marks the top-left).")
        if R.work_dpi < 72:
            raise ConfigError("rectify.work_dpi must be >= 72.")
        if G.ambiguous_policy not in ("tentative", "zero"):
            raise ConfigError("grading.ambiguous_policy must be 'tentative' or 'zero'.")
        if not (0 < G.faint_threshold < G.mark_threshold <= 1):
            raise ConfigError("Need 0 < grading.faint_threshold < mark_threshold <= 1.")
        if not (0 < B.inner_frac <= 1):
            raise ConfigError("bubbles.inner_frac must be in (0, 1].")
        from .layout import validate_layout   # local import: layout imports config
        validate_layout(L)


def _build(cls, data: Optional[Dict[str, Any]], path: str):
    data = dict(data or {})
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ConfigError(f"Unknown key(s) in '{path}': {sorted(unknown)}. Valid: {sorted(known)}.")
    return cls(**data)


def apply_overrides(data: Dict[str, Any], overrides: Sequence[str]) -> Dict[str, Any]:
    """Apply ``section.key=value`` strings (values parsed as YAML scalars)."""
    for item in overrides:
        if "=" not in item:
            raise ConfigError(f"Override '{item}' must look like section.key=value.")
        key, raw = item.split("=", 1)
        try:
            value = yaml.safe_load(raw)
        except yaml.YAMLError as exc:
            raise ConfigError(f"Cannot parse value in override '{item}': {exc}") from exc
        node = data
        parts = key.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return data


def load_config(path: Optional[str | Path] = None, overrides: Sequence[str] = ()) -> Config:
    data: Dict[str, Any] = {}
    if path is not None:
        p = Path(path)
        if not p.is_file():
            raise ConfigError(f"Config file not found: {p}")
        try:
            data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise ConfigError(f"Could not parse YAML in {p}: {exc}") from exc
        if not isinstance(data, dict):
            raise ConfigError(f"{p} must contain a YAML mapping.")
    apply_overrides(data, overrides)
    return Config.from_dict(data)
