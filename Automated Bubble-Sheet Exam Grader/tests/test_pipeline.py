import cv2
import numpy as np

from bubblegrader.pipeline import flag_duplicate_ids, grade_image
from conftest import key_answers


def codes(res):
    return {f.code for f in res.flags}


def test_clean_sheet_read_exactly(cfg, key, make_photo):
    answers = key_answers(cfg, wrong=(3, 17), blank=(9,))
    photo, intended = make_photo(answers, "20240017")
    res, dbg = grade_image(photo, "a.jpg", cfg, key)
    assert res.status == "graded", res.flags
    assert res.answer_string() == intended
    assert res.student_id == "20240017"
    assert res.score == 37 and res.max_score == 40 and res.percent == 92.5
    assert dbg is not None and res.registration.grid_matched_fraction > 0.9


def test_rotated_upside_down_sheet(cfg, key, make_photo):
    photo, intended = make_photo(key_answers(cfg, wrong=(1,)), "00000042", rotation=180 + 5)
    res, _ = grade_image(photo, "r.jpg", cfg, key)
    assert res.answer_string() == intended and res.student_id == "00000042"


def test_multiple_marks_flagged_and_not_scored(cfg, key, make_photo):
    photo, intended = make_photo(key_answers(cfg), p_multiple=1.0, seed=3)    # every answer double-marked
    res, _ = grade_image(photo, "m.jpg", cfg, key)
    assert res.status == "needs_review"
    assert set(res.answer_string()) == {"*"}
    assert res.score == 0 and "multiple_marks" in codes(res)
    assert all(f.question for f in res.flags if f.code == "multiple_marks")


def test_faint_marks_flagged_not_silently_graded_blank(cfg, key, make_photo):
    photo, intended = make_photo(key_answers(cfg), p_faint=1.0, seed=4)
    res, _ = grade_image(photo, "f.jpg", cfg, key)
    # a faint mark must never be read as a confident answer or as blank without a flag
    for q in res.questions:
        assert q.status in ("ambiguous", "answered"), (q.question, q.status, q.fills)
        if q.status == "ambiguous":
            assert any(f.question == q.question for f in res.flags)
    assert res.status == "needs_review"


def test_erasure_smudge_does_not_change_answer(cfg, key, make_photo):
    photo, intended = make_photo(key_answers(cfg), p_erased=1.0, seed=5)
    res, _ = grade_image(photo, "e.jpg", cfg, key)
    wrong = [q.question for q, c in zip(res.questions, intended) if q.answer != c and q.status == "answered"]
    assert wrong == []        # may be flagged for review, but never silently changed


def test_blank_sheet_flagged(cfg, key, make_photo):
    photo, _ = make_photo({q: "" for q in range(1, 41)}, student_id="")
    res, _ = grade_image(photo, "b.jpg", cfg, key)
    assert res.status == "needs_review"
    assert {"mostly_blank", "id_missing"} <= codes(res)


def test_missing_id_flagged(cfg, key, make_photo):
    photo, _ = make_photo(key_answers(cfg), student_id="")
    res, _ = grade_image(photo, "n.jpg", cfg, key)
    assert res.student_id is None and "id_missing" in codes(res)


def test_unusable_photo_reports_failure_not_garbage(cfg, key):
    res, dbg = grade_image(np.full((1000, 800, 3), 128, np.uint8), "x.jpg", cfg, key)
    assert res.status == "failed" and res.score is None and dbg is None
    assert res.flags[0].severity == "error"


def test_duplicate_ids_flagged(cfg, key, make_photo):
    r1, _ = grade_image(make_photo(key_answers(cfg), "11112222", seed=1)[0], "one.jpg", cfg, key)
    r2, _ = grade_image(make_photo(key_answers(cfg), "11112222", seed=2)[0], "two.jpg", cfg, key)
    r3, _ = grade_image(make_photo(key_answers(cfg), "33334444", seed=3)[0], "three.jpg", cfg, key)
    flag_duplicate_ids([r1, r2, r3])
    assert "duplicate_id" in codes(r1) and "duplicate_id" in codes(r2) and "duplicate_id" not in codes(r3)
    assert r1.status == r2.status == "needs_review" and r3.status == "graded"


def test_shadow_and_lighting_gradient(cfg, key, make_photo):
    photo, intended = make_photo(key_answers(cfg, wrong=(5, 6)), light=0.35, seed=8, noise=4.0)
    res, _ = grade_image(photo, "l.jpg", cfg, key)
    assert res.answer_string() == intended


def test_jpeg_and_blur(cfg, key, make_photo):
    photo, intended = make_photo(key_answers(cfg), blur=1.4, noise=5.0, seed=9)
    ok, enc = cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, 60])
    photo = cv2.imdecode(enc, 1)
    res, _ = grade_image(photo, "j.jpg", cfg, key)
    assert res.answer_string() == intended
