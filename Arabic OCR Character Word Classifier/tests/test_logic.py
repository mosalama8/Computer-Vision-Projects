"""Logic tests: numbers and tiny hand-built arrays only (no image files).
Tests that need PyTorch are skipped when it is not installed."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import ascii_glyph, detect_orientation  # noqa: E402
from src.labels import AHCD_LETTERS, AHCD_NAMES, DOT_FAMILIES, family_ids  # noqa: E402
from src.metrics import (cer, confusion_matrix, error_breakdown, levenshtein, per_class_report,  # noqa: E402
                         top_confusions, wer)
from src.preprocess import ensure_light_background, normalize_glyph  # noqa: E402
from src.report import write_report  # noqa: E402
from src.segment import (Comp, assign_lines, attach_dots, find_split_column, split_bases_and_dots,  # noqa: E402
                         split_words)


# ------------------------------------------------------------------ labels --------------
def test_class_lists_are_consistent():
    assert len(AHCD_LETTERS) == len(AHCD_NAMES) == 28
    assert len(set(AHCD_LETTERS)) == 28 and len(set(AHCD_NAMES)) == 28
    assert AHCD_LETTERS[0] == "ا" and AHCD_NAMES[0] == "alef" and AHCD_LETTERS[-1] == "ي"


def test_dot_families_only_contain_real_letters_and_never_overlap():
    flat = [c for fam in DOT_FAMILIES for c in fam]
    assert set(flat) <= set(AHCD_LETTERS) and len(flat) == len(set(flat))


def test_family_ids_group_dot_siblings():
    fam = family_ids(AHCD_LETTERS)
    idx = {c: i for i, c in enumerate(AHCD_LETTERS)}
    assert fam[idx["ب"]] == fam[idx["ت"]] == fam[idx["ث"]]
    assert fam[idx["ج"]] == fam[idx["ح"]] == fam[idx["خ"]]
    assert fam[idx["ب"]] != fam[idx["ج"]] and fam[idx["ا"]] not in (fam[idx["ب"]], fam[idx["ج"]])


# ------------------------------------------------------------------ metrics -------------
def test_edit_distance_and_error_rates():
    assert levenshtein("كتاب", "كتاب") == 0
    assert levenshtein("كتاب", "كتب") == 1
    assert levenshtein("", "abc") == 3
    assert cer("كتاب", "كتب") == 0.25
    assert cer("ك ت ا ب", "كتب") == 0.25                     # spaces are ignored
    assert wer("هذا كتاب جميل", "هذا كتب جميل") == pytest.approx(1 / 3)
    assert wer("a b", "a b") == 0


def test_confusion_and_top_confusions():
    letters = ["ا", "ب", "ت"]
    y_true = [0, 1, 1, 1, 2, 2]
    y_pred = [0, 1, 2, 2, 2, 1]
    cm = confusion_matrix(y_true, y_pred, 3)
    assert cm.tolist() == [[1, 0, 0], [0, 1, 2], [0, 1, 1]]
    p, r, f1 = per_class_report(cm)
    assert p[0] == 1.0 and r[1] == pytest.approx(1 / 3)
    assert top_confusions(cm, letters, 1) == [("ب", "ت", 2)]


def test_dot_only_errors_are_separated_from_shape_errors():
    idx = {c: i for i, c in enumerate(AHCD_LETTERS)}
    y_true = [idx["ب"], idx["ب"], idx["ب"], idx["ج"]]
    y_pred = [idx["ت"], idx["ث"], idx["ج"], idx["ج"]]        # two dot-only errors, one shape error, one correct
    b = error_breakdown(y_true, y_pred, AHCD_LETTERS)
    assert b["errors"] == 3 and b["dot_only_errors"] == 2
    assert b["dot_only_share"] == pytest.approx(2 / 3) and b["family_accuracy"] == pytest.approx(3 / 4)


def test_report_files_are_written(tmp_path):
    y = np.array([0, 1, 1, 2, 3, 3])
    s = write_report(tmp_path, y, np.array([0, 1, 2, 2, 3, 2]), AHCD_LETTERS)
    assert s["n"] == 6 and 0 < s["accuracy"] < 1
    for name in ("metrics.json", "confusion.csv", "report.txt"):
        assert (tmp_path / name).exists()
    assert "alef" in (tmp_path / "report.txt").read_text(encoding="utf-8")


# ------------------------------------------------------------------ segmentation ------------
def C(i, x, y, w, h):
    return Comp(i, x, y, w, h, int(w * h * 0.8))


def test_dots_are_separated_from_letter_bodies():
    comps = [C(1, 100, 100, 80, 40), C(2, 130, 150, 14, 14), C(3, 300, 80, 20, 120)]
    bases, dots, ref_h = split_bases_and_dots(comps)
    assert {c.id for c in bases} == {1, 3} and {c.id for c in dots} == {2}


def test_dots_attach_to_the_correct_letter_above_or_below():
    left, right = C(1, 100, 100, 80, 40), C(2, 300, 100, 80, 40)
    dots = [C(3, 130, 70, 12, 12), C(4, 150, 70, 12, 12),          # two dots above the left letter
            C(5, 330, 150, 12, 12)]                                  # one dot below the right letter
    groups = attach_dots([left, right], dots, ref_h=40)
    by_base = {g.base.id: g for g in groups}
    assert len(by_base[1].dots) == 2 and len(by_base[2].dots) == 1
    assert by_base[1].box[1] == 70                                    # the box grew to include the dots


def test_far_away_specks_are_dropped_as_noise():
    groups = attach_dots([C(1, 100, 100, 80, 40)], [C(2, 900, 700, 8, 8)], ref_h=40)
    assert groups[0].dots == []


def test_lines_are_top_to_bottom_and_letters_right_to_left():
    letters = [C(i, x, y, 40, 60) for i, (x, y) in enumerate([(100, 100), (300, 105), (200, 98), (120, 300), (320, 296)])]
    groups = attach_dots(letters, [], ref_h=60)
    lines = assign_lines(groups)
    assert len(lines) == 2
    assert [g.base.id for g in lines[0]] == [1, 2, 0]                 # x = 300, 200, 100: right to left
    assert [g.base.id for g in lines[1]] == [4, 3]


def test_words_are_split_at_the_large_gaps():
    # eight letters of width 40 written right to left; letters 4 and 5 are separated by a wide gap
    xs = [1000, 940, 880, 820, 600, 540, 480, 420]
    line = attach_dots([C(i, x, 100, 40, 60) for i, x in enumerate(xs)], [], ref_h=60)
    words = split_words(sorted(line, key=lambda g: -g.cx))
    assert [len(w) for w in words] == [4, 4]


def test_evenly_spaced_letters_form_one_word():
    xs = [1000, 940, 880, 820, 760]
    line = attach_dots([C(i, x, 100, 40, 60) for i, x in enumerate(xs)], [], ref_h=60)
    assert len(split_words(sorted(line, key=lambda g: -g.cx))) == 1


def test_a_thin_neck_is_found_and_a_solid_blob_is_not():
    neck = np.array([60] * 20 + [3] * 4 + [60] * 20)
    assert find_split_column(neck) in range(18, 26)
    assert find_split_column(np.array([60] * 44)) is None


# ------------------------------------------------------------------ preprocessing (tiny arrays) ---
def _bar():
    a = np.ones((20, 20), np.float32)
    a[3:17, 9:11] = 0.0                                               # a tall dark stroke on a light page
    return a


def test_polarity_is_normalised():
    dark_on_light = _bar()
    light_on_dark = 1.0 - dark_on_light
    assert np.allclose(ensure_light_background(light_on_dark), dark_on_light, atol=1e-5)
    assert np.allclose(ensure_light_background(dark_on_light), dark_on_light, atol=1e-5)


def test_glyph_normalisation_is_centred_scaled_and_polarity_independent():
    g1, g2 = normalize_glyph(_bar()), normalize_glyph(1.0 - _bar())
    assert g1.shape == (32, 32) and g1.dtype == np.float32 and 0 <= g1.min() and g1.max() <= 1
    assert np.allclose(g1, g2, atol=1e-5)
    ys, xs = np.nonzero(g1 < 0.5)
    assert abs((ys.min() + ys.max()) / 2 - 15.5) < 1.5 and abs((xs.min() + xs.max()) / 2 - 15.5) < 1.5
    assert ys.max() - ys.min() > 20 and xs.max() - xs.min() < 6       # tall and thin stays tall and thin


def test_blank_input_gives_a_blank_glyph():
    assert np.allclose(normalize_glyph(np.ones((10, 10), np.float32)), 1.0)


def test_csv_orientation_detection_uses_the_alef_shape():
    tall = np.full((32, 32), 255, np.float32)
    tall[4:28, 15:17] = 0
    X = np.stack([tall] * 5)
    y = np.zeros(5, int)
    assert detect_orientation(X, y) == "as-is"
    assert detect_orientation(np.transpose(X, (0, 2, 1)), y) == "transpose"


def test_ascii_preview_has_one_line_per_pixel_row():
    assert len(ascii_glyph(np.ones((32, 32), np.float32)).splitlines()) == 32


# ------------------------------------------------------------------ PyTorch (skipped if missing) ----
def test_augmentation_keeps_shape_range_and_background():
    torch = pytest.importorskip("torch")
    from src.augment import random_affine_batch
    x = torch.ones(8, 1, 32, 32)
    x[:, :, 8:24, 15:17] = 0.0
    out = random_affine_batch(x)
    assert out.shape == x.shape and float(out.min()) >= 0.0 and float(out.max()) <= 1.0 + 1e-5
    assert float(random_affine_batch(torch.ones(4, 1, 32, 32)).min()) > 0.999     # pure background stays background


def test_small_cnn_forward_and_frozen_backbone_stays_in_eval_mode():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from src.models import build_model, count_params
    m = build_model("small_cnn", 28)
    assert m(torch.rand(4, 1, 32, 32)).shape == (4, 28)
    f = build_model("resnet18", 28, mode="frozen", pretrained=False)
    f.train()
    assert not f.backbone.training and f.head.training
    total, trainable = count_params(f)
    assert 0 < trainable < total * 0.01                                # only the head is trainable
    assert f(torch.rand(2, 1, 32, 32)).shape == (2, 28)
