import csv
import json

import cv2

from bubblegrader.analysis import item_analysis
from bubblegrader.cli import main
from bubblegrader.overrides import apply_manual_overrides, parse_overrides, overrides_to_csv
from bubblegrader.pipeline import grade_batch
from bubblegrader.reports import answers_matrix_csv, review_rows, write_reports
from conftest import KEY_STRING, key_answers


def _write(tmp, cfg, make_photo):
    d = tmp / "imgs"
    d.mkdir()
    specs = {"ok.jpg": (key_answers(cfg, wrong=(2,)), "10000001", {}),
             "multi.jpg": (key_answers(cfg), "10000002", {"p_multiple": 0.1, "seed": 11})}
    for name, (ans, sid, kw) in specs.items():
        photo, _ = make_photo(ans, sid, **kw)
        cv2.imwrite(str(d / name), photo)
    cv2.imwrite(str(d / "junk.jpg"), cv2.cvtColor(cv2.imread(str(d / "ok.jpg"), 0)[:300, :300], cv2.COLOR_GRAY2BGR))
    (d / "notes.txt").write_text("not an image")
    return d


def test_batch_reports_and_review_queue(tmp_path, cfg, key, make_photo):
    d = _write(tmp_path, cfg, make_photo)
    from bubblegrader.imageio import list_images
    results, _ = grade_batch(list_images(d), cfg, key)
    assert [r.file for r in results] == ["junk.jpg", "multi.jpg", "ok.jpg"]      # .txt ignored
    by = {r.file: r for r in results}
    assert by["ok.jpg"].status == "graded" and by["ok.jpg"].score == 39
    assert by["multi.jpg"].status == "needs_review" and by["junk.jpg"].status == "failed"
    queue = {r["file"]: r for r in review_rows(results)}
    assert set(queue) == {"multi.jpg", "junk.jpg"}
    assert "multiple_marks" in queue["multi.jpg"]["reasons"] and queue["multi.jpg"]["questions"]
    ia = item_analysis(results, key, cfg)
    assert ia.exam.n_sheets == 2                                                  # failed sheet excluded
    paths = write_reports(tmp_path / "o", results, ia, key, cfg)
    assert set(paths) >= {"results.csv", "answers_matrix.csv", "item_analysis.csv", "review_queue.csv",
                          "summary.json"}
    summary = json.loads(paths["summary.json"].read_text())
    assert summary["status_counts"] == {"graded": 1, "needs_review": 1, "failed": 1}
    rows = list(csv.DictReader(open(paths["answers_matrix.csv"])))
    assert len(rows) == 2 and rows[0]["Q1"] in "ABCDE-*?"


def test_overrides_roundtrip_and_effect(tmp_path, cfg, key, make_photo):
    d = _write(tmp_path, cfg, make_photo)
    from bubblegrader.imageio import list_images
    results, _ = grade_batch(list_images(d), cfg, key)
    multi = next(r for r in results if r.file == "multi.jpg")
    qs = [f.question for f in multi.review_flags if f.question]
    ov = {"multi.jpg": {str(q): KEY_STRING[q - 1] for q in qs}}
    ov2 = parse_overrides(overrides_to_csv(ov), cfg)
    assert ov2 == ov
    fixed = {r.file: r for r in apply_manual_overrides(results, key, cfg, ov2)}
    assert fixed["multi.jpg"].score == 40 and fixed["multi.jpg"].status == "graded"
    assert multi.score < 40                                                       # input not mutated


def test_cli_template_and_grade(tmp_path, cfg, make_photo, capsys):
    assert main(["template", "--out", str(tmp_path / "sheet"), "--dpi", "100"]) == 0
    assert (tmp_path / "sheet.png").exists() and (tmp_path / "sheet.pdf").stat().st_size > 1000
    d = _write(tmp_path, cfg, make_photo)
    out = tmp_path / "out"
    rc = main(["grade", str(d), "--key-string", KEY_STRING, "--out", str(out)])
    assert rc == 0
    assert (out / "results.csv").exists() and (out / "annotated" / "ok_graded.png").exists()
    assert "NEED REVIEW" in capsys.readouterr().out


def test_cli_errors_are_friendly(tmp_path, capsys):
    assert main(["grade", str(tmp_path), "--key-string", "ABC"]) == 2
    assert "40 questions" in capsys.readouterr().err
    assert main(["grade", str(tmp_path / "nope"), "--key-string", KEY_STRING]) == 2
    assert main(["template", "--set", "grading.mark_treshold=1"]) == 2
