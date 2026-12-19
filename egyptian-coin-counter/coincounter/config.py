"""Configuration loading, validation and CLI-style overrides.

Everything tunable lives here as dataclasses with *conservative defaults*.
Nothing in this file encodes Egyptian coin sizes: the denominations list is
filled in by the user (see README, "Adding denominations").
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml

from .models import ConfigError

# Published standard, offered purely as a convenience preset in the UI/CLI.
# ISO/IEC 7810 ID-1 (bank card): 85.60 x 53.98 mm.  Use ONLY if your
# reference object really is a standard bank card.
REFERENCE_PRESETS: Dict[str, Dict[str, float]] = {
    "ISO/IEC 7810 ID-1 bank card (85.60 x 53.98 mm)": {"width_mm": 85.60, "height_mm": 53.98},
}


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #
@dataclass
class QualityConfig:
    min_dimension_px: int = 400          # reject images smaller than this
    max_pixels: int = 120_000_000        # guard against decompression bombs
    low_contrast_std: float = 8.0        # gray std-dev below this => error
    blur_warn_below: float = 30.0        # Laplacian variance heuristic (UNVALIDATED)


@dataclass
class PreprocessConfig:
    max_dimension: int = 1600            # downscale for detection only (0 = off)
    use_clahe: bool = False
    clahe_clip: float = 2.0
    median_kernel: int = 0               # extra median blur, odd, 0 = off
    blur_kernel: int = 9                 # Gaussian kernel, odd
    blur_sigma: float = 0.0              # 0 => OpenCV derives it from the kernel


@dataclass
class HoughConfig:
    method: str = "gradient"             # gradient | gradient_alt
    dp: float = 1.2
    param1: float = 100.0                # Canny high threshold
    param2: float = 30.0                 # accumulator threshold (alt: 0..1)
    min_radius_frac: float = 0.02        # of min(image h, w), at detection scale
    max_radius_frac: float = 0.08
    min_radius_px: Optional[float] = None  # original-image px; overrides frac
    max_radius_px: Optional[float] = None
    min_dist_factor: float = 1.8         # min centre distance = factor * min radius
    max_circles: int = 200
    refine_radius: bool = True           # edge-fit refinement; falls back to raw Hough (UNVALIDATED on real photos)
    refine_search_frac: float = 0.25
    refine_rays: int = 72
    # --- false-circle rejection (thresholds tuned on a handful of real photos only) ---
    edge_grad_min: float = 5.0           # gray-level step counted as an edge
    min_edge_support: float = 0.7        # fraction of the rim that must show an edge (0 = off)
    # --- bimetallic coins: Hough may lock onto the inner disc instead of the outer rim ---
    complete_outer_ring: bool = True
    ring_ratio_min: float = 1.3          # search outer ring at 1.3x .. 1.56x the found radius
    ring_ratio_max: float = 1.56
    ring_min_support: float = 0.8        # fraction of the outer ring that must show an edge


@dataclass
class RectangleRef:
    width_mm: Optional[float] = None
    height_mm: Optional[float] = None
    aspect_tolerance: float = 0.08       # relative error allowed on aspect ratio
    min_area_frac: float = 0.01          # of image area
    max_area_frac: float = 0.45
    min_rectangularity: float = 0.85     # contour area / min-area-rect area
    scale_disagreement_warn: float = 0.03  # long vs short side scale mismatch


@dataclass
class CircleRef:
    diameter_mm: Optional[float] = None
    # largest | smallest | leftmost | rightmost | topmost | bottommost
    selector: str = "largest"


@dataclass
class RulerRef:
    """A ruler / scale bar: scale comes from the spacing of its regularly spaced tick marks."""
    tick_mm: float = 1.0                 # distance between the finest tick marks, in mm
    min_aspect: float = 5.0              # ruler must be at least this much longer than wide
    min_area_frac: float = 0.02
    max_area_frac: float = 0.5
    min_rectangularity: float = 0.7      # convex-hull area / bounding box (translucent rulers are ragged)
    min_tick_px: float = 2.0             # accepted tick spacing range in pixels
    max_tick_px: float = 40.0
    min_peak_ratio: float = 6.0          # tick-signal strength vs spectrum background
    tilt_warn: float = 0.03              # warn if tick spacing varies more than this along the ruler
    max_disagreement: float = 0.25       # error above this (mm/cm marks probably confused)


@dataclass
class ReferenceConfig:
    mode: str = "rectangle"              # rectangle | circle | ruler | manual
    rectangle: RectangleRef = field(default_factory=RectangleRef)
    ruler: RulerRef = field(default_factory=RulerRef)
    circle: CircleRef = field(default_factory=CircleRef)
    manual_px_per_mm: Optional[float] = None


@dataclass
class ClassifyConfig:
    tolerance_mm_default: float = 0.75   # used when a denomination has none
    ambiguity_margin_mm: float = 0.5     # best vs 2nd-best gap below this => ambiguous
    min_confidence_warn: float = 0.5
    count_ambiguous: bool = True         # include ambiguous coins in totals
    overlap_ratio: float = 0.92          # centre dist < ratio*(r1+r2) => overlap
    overlap_confidence_penalty: float = 0.5
    edge_confidence_penalty: float = 0.5
    # --- optional, UNVALIDATED colour tie-break ---
    use_color: bool = False
    color_max_distance: float = 40.0
    color_confidence_cap: float = 0.6
    # --- optional appearance check (gold / silver / bimetal / holed); UNVALIDATED ---
    # Scene-relative thresholds (absolute saturation changed ~2x between photos taken under
    # different light).  Set from 4 real photos only; see coincounter/appearance.py.
    use_appearance: bool = False
    bimetal_ratio_max: float = 0.5        # rim_sat / centre_sat below this => bimetal
    plain_sat_rel_min: float = 0.5        # plain coin: centre_sat / (scene's strong colour) >= => gold
    scene_sat_floor: float = 40.0         # if even the most saturated coin is below this => all silver
    hole_dist_max: float = 14.0           # centre ~ paper colour (Lab distance) => holed coin
    appearance_only_confidence: float = 0.5   # when a denomination has no diameter yet


@dataclass
class Denomination:
    id: str
    label: str
    value: float                          # in the main currency unit
    diameter_mm: Optional[float] = None   # None => cannot be classified yet
    tolerance_mm: Optional[float] = None
    enabled: bool = True
    color_hsv: Optional[List[float]] = None  # OpenCV scale: H 0-179, S/V 0-255
    appearance: Optional[str] = None      # gold | silver | bimetal | holed (needs use_appearance)
    note: str = ""


@dataclass
class CurrencyConfig:
    code: str = "EGP"
    symbol: str = "EGP"
    decimals: int = 2


@dataclass
class Config:
    currency: CurrencyConfig = field(default_factory=CurrencyConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    hough: HoughConfig = field(default_factory=HoughConfig)
    reference: ReferenceConfig = field(default_factory=ReferenceConfig)
    classify: ClassifyConfig = field(default_factory=ClassifyConfig)
    denominations: List[Denomination] = field(default_factory=list)

    # ------------------------------------------------------------------ #
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "Config":
        data = dict(data or {})
        allowed = {f.name for f in fields(cls)} | {"denominations_file"}
        unknown = set(data) - allowed
        if unknown:
            raise ConfigError(
                f"Unknown top-level config key(s): {sorted(unknown)}. "
                f"Valid keys: {sorted(allowed)}."
            )
        data.pop("denominations_file", None)  # handled in load_config()

        ref = dict(data.get("reference") or {})
        reference = _build(
            ReferenceConfig,
            {k: v for k, v in ref.items() if k not in ("rectangle", "circle", "ruler")},
            "reference",
        )
        reference.rectangle = _build(RectangleRef, ref.get("rectangle"), "reference.rectangle")
        reference.circle = _build(CircleRef, ref.get("circle"), "reference.circle")
        reference.ruler = _build(RulerRef, ref.get("ruler"), "reference.ruler")

        dens_raw = data.get("denominations") or []
        if not isinstance(dens_raw, list):
            raise ConfigError("'denominations' must be a list of mappings.")
        dens = [_build(Denomination, d, f"denominations[{i}]") for i, d in enumerate(dens_raw)]

        cfg = cls(
            currency=_build(CurrencyConfig, data.get("currency"), "currency"),
            quality=_build(QualityConfig, data.get("quality"), "quality"),
            preprocess=_build(PreprocessConfig, data.get("preprocess"), "preprocess"),
            hough=_build(HoughConfig, data.get("hough"), "hough"),
            reference=reference,
            classify=_build(ClassifyConfig, data.get("classify"), "classify"),
            denominations=dens,
        )
        cfg.validate()
        return cfg

    # ------------------------------------------------------------------ #
    def validate(self) -> None:
        p, h, r, c = self.preprocess, self.hough, self.reference, self.classify
        for name, k in (("preprocess.blur_kernel", p.blur_kernel),):
            if k < 1 or k % 2 == 0:
                raise ConfigError(f"{name} must be a positive odd integer (got {k}).")
        if p.median_kernel not in (0,) and (p.median_kernel < 3 or p.median_kernel % 2 == 0):
            raise ConfigError("preprocess.median_kernel must be 0 (off) or an odd integer >= 3.")
        if h.method not in ("gradient", "gradient_alt"):
            raise ConfigError("hough.method must be 'gradient' or 'gradient_alt'.")
        if not (0 < h.min_radius_frac < h.max_radius_frac <= 0.5):
            raise ConfigError(
                "hough.min_radius_frac and max_radius_frac must satisfy "
                "0 < min < max <= 0.5."
            )
        if h.dp <= 0 or h.param1 <= 0 or h.param2 <= 0:
            raise ConfigError("hough.dp, param1 and param2 must be > 0.")
        if not (0 <= h.min_edge_support <= 1 and 0 < h.ring_min_support <= 1):
            raise ConfigError("hough.min_edge_support / ring_min_support must be within 0..1.")
        if not (1.0 < h.ring_ratio_min < h.ring_ratio_max <= 2.0):
            raise ConfigError("hough.ring_ratio_min/max must satisfy 1 < min < max <= 2.")
        if r.mode not in ("rectangle", "circle", "ruler", "manual"):
            raise ConfigError("reference.mode must be 'rectangle', 'circle', 'ruler' or 'manual'.")
        if r.ruler.tick_mm <= 0 or not (0 < r.ruler.min_tick_px < r.ruler.max_tick_px):
            raise ConfigError("reference.ruler: tick_mm must be > 0 and 0 < min_tick_px < max_tick_px.")
        if r.circle.selector not in (
            "largest", "smallest", "leftmost", "rightmost", "topmost", "bottommost"
        ):
            raise ConfigError("reference.circle.selector is not a recognised value.")
        for label, v in (
            ("reference.rectangle.width_mm", r.rectangle.width_mm),
            ("reference.rectangle.height_mm", r.rectangle.height_mm),
            ("reference.circle.diameter_mm", r.circle.diameter_mm),
            ("reference.manual_px_per_mm", r.manual_px_per_mm),
        ):
            if v is not None and v <= 0:
                raise ConfigError(f"{label} must be positive.")
        if c.ambiguity_margin_mm <= 0 or c.tolerance_mm_default <= 0:
            raise ConfigError("classify.ambiguity_margin_mm and tolerance_mm_default must be > 0.")
        seen = set()
        for d in self.denominations:
            if d.id in seen:
                raise ConfigError(f"Duplicate denomination id '{d.id}'.")
            seen.add(d.id)
            if d.diameter_mm is not None and d.diameter_mm <= 0:
                raise ConfigError(f"Denomination '{d.id}': diameter_mm must be positive.")
            if d.tolerance_mm is not None and d.tolerance_mm <= 0:
                raise ConfigError(f"Denomination '{d.id}': tolerance_mm must be positive.")
            if d.appearance is not None and d.appearance not in ("gold", "silver", "bimetal", "holed"):
                raise ConfigError(
                    f"Denomination '{d.id}': appearance must be gold, silver, bimetal or holed.")

    # ------------------------------------------------------------------ #
    def money(self, value: float) -> str:
        c = self.currency
        return f"{value:.{c.decimals}f} {c.symbol}"


def _build(cls, data: Optional[Dict[str, Any]], path: str):
    """Instantiate a dataclass from a dict, rejecting unknown keys (typo guard)."""
    data = dict(data or {})
    if not isinstance(data, dict):
        raise ConfigError(f"Section '{path}' must be a mapping.")
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ConfigError(
            f"Unknown key(s) in '{path}': {sorted(unknown)}. Valid keys: {sorted(known)}."
        )
    try:
        return cls(**data)
    except TypeError as exc:  # e.g. missing required field
        raise ConfigError(f"Invalid '{path}': {exc}") from exc


# --------------------------------------------------------------------------- #
# Loading / overrides
# --------------------------------------------------------------------------- #
def load_config_dict(path: Optional[str | Path]) -> Dict[str, Any]:
    """Read a YAML file (and its optional ``denominations_file``) into a dict."""
    if path is None:
        return {}
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"Config file not found: {p}")
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Could not parse YAML in {p}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{p} must contain a YAML mapping at the top level.")
    dfile = data.get("denominations_file")
    if dfile:
        dp = (p.parent / dfile) if not Path(dfile).is_absolute() else Path(dfile)
        if not dp.is_file():
            raise ConfigError(
                f"denominations_file '{dfile}' (resolved to {dp}) does not exist. "
                "Create it or remove the key."
            )
        try:
            dd = yaml.safe_load(dp.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise ConfigError(f"Could not parse YAML in {dp}: {exc}") from exc
        data["denominations"] = dd.get("denominations", dd) if isinstance(dd, dict) else dd
    return data


def apply_overrides(data: Dict[str, Any], overrides: Sequence[str]) -> Dict[str, Any]:
    """Apply ``section.key=value`` overrides (values parsed as YAML scalars)."""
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
            if not isinstance(node, dict):
                raise ConfigError(f"Override '{item}': '{part}' is not a section.")
        node[parts[-1]] = value
    return data


def load_config(path: Optional[str | Path] = None, overrides: Sequence[str] = ()) -> Config:
    data = load_config_dict(path)
    apply_overrides(data, overrides)
    return Config.from_dict(data)
