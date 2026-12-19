"""All tunable thresholds in one place.

IMPORTANT: every number here is a HEURISTIC DEFAULT, not a validated value.
Tune them on your own photos and write the final values in your report.
"""
from dataclasses import dataclass


@dataclass
class Config:
    # reference
    marker_id: int = 0
    min_ref_side_px: float = 30.0      # below this the reference is rejected
    warn_ref_side_px: float = 100.0    # below this a warning is shown
    ref_expand_aruco: float = 1.7      # grow marker polygon to also hide its white quiet zone
    ref_expand_card: float = 1.05
    ref_sigma_px: float = 0.5          # ASSUMED corner localisation noise (1 sigma) for sensitivity test
    mc_samples: int = 200
    scale_ratio_warn: float = 0.05     # warn if object/reference local scale differs by >5 %
    # image quality
    strict_quality: bool = True        # blur/dark image => error (False => warning only)
    blur_var_min: float = 25.0         # variance of Laplacian at 1000 px width; tune per camera
    mean_gray_min: float = 30.0
    mean_gray_max: float = 235.0
    # segmentation
    ring_frac: float = 0.04            # border band (fraction of short side) used to learn background colour
    l_weight: float = 0.5              # <1 reduces influence of brightness (shadows) vs colour
    min_contrast_de: float = 12.0      # minimum object/background colour distance (CIELAB units)
    min_threshold_de: float = 8.0
    min_area_frac: float = 0.0003
    second_obj_frac: float = 0.25
    max_area_frac: float = 0.5
    min_solidity: float = 0.85
    red_a_min: float = 8.0             # multi mode: min CIELAB a* above background to count as red produce
    yellow_b_min: float = 12.0         # multi mode: pale/cream cut produce has a clearly positive b* (ruler is bluish)
    scale_pick_sigma_px: float = 1.0   # ASSUMED error when picking the 2 ruler marks (1 sigma)
    # calibration
    max_rms_warn: float = 1.0          # px; common rule of thumb, not a guarantee
    seed: int = 0
