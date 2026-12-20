"""Evaluation metric arithmetic and report rendering tests."""

from __future__ import annotations

import pytest

from parksense.evaluation import (
    _normalise_label,
    aggregate_records,
    binary_metrics,
    report_markdown,
)


def records(*rows):
    return [{"truth": truth, "pred": pred} for truth, pred in rows]


def test_binary_metrics_hand_computed_example():
    rows = records(
        ("occupied", "occupied"),
        ("occupied", "occupied"),
        ("occupied", "free"),
        ("occupied", "uncertain"),
        ("free", "occupied"),
        ("free", "free"),
        ("free", "free"),
        ("free", "free"),
    )
    metrics = binary_metrics(rows)
    assert metrics["total_labels"] == 8
    assert metrics["confusion_matrix"] == {
        "truth_rows": ["occupied", "free"],
        "prediction_columns": ["occupied", "free", "uncertain"],
        "matrix": [[2, 1, 1], [1, 3, 0]],
    }
    assert metrics["decisive_predictions"] == 7
    assert metrics["correct_decisive"] == 5
    assert metrics["strict_correct"] == 5
    assert metrics["uncertain_predictions"] == 1
    assert metrics["accuracy_decisive"] == pytest.approx(5 / 7, abs=1e-4)
    assert metrics["accuracy_strict"] == pytest.approx(5 / 8, abs=1e-4)
    assert metrics["coverage"] == pytest.approx(7 / 8, abs=1e-4)
    assert metrics["uncertain_rate"] == pytest.approx(1 / 8, abs=1e-4)

    occupied = metrics["classes"]["occupied"]
    assert occupied == {
        "support": 4,
        "predicted_positive_decisive": 3,
        "tp": 2,
        "fp": 1,
        "fn": 2,
        "precision": pytest.approx(2 / 3, abs=1e-4),
        "recall": pytest.approx(2 / 4, abs=1e-4),
        "f1": pytest.approx(4 / 7, abs=1e-4),
    }
    free = metrics["classes"]["free"]
    assert free == {
        "support": 4,
        "predicted_positive_decisive": 4,
        "tp": 3,
        "fp": 1,
        "fn": 1,
        "precision": pytest.approx(3 / 4, abs=1e-4),
        "recall": pytest.approx(3 / 4, abs=1e-4),
        "f1": pytest.approx(3 / 4, abs=1e-4),
    }


def test_uncertain_predictions_count_as_errors_for_strict_accuracy():
    rows = records(("occupied", "uncertain"), ("free", "uncertain"))
    metrics = binary_metrics(rows)
    assert metrics["decisive_predictions"] == 0
    assert metrics["accuracy_decisive"] is None, "no decisive predictions -> undefined, not 100%"
    assert metrics["accuracy_strict"] == 0.0
    assert metrics["coverage"] == 0.0
    assert metrics["uncertain_rate"] == 1.0
    assert metrics["classes"]["occupied"]["recall"] == 0.0
    assert metrics["classes"]["occupied"]["precision"] is None
    assert metrics["classes"]["occupied"]["f1"] is None


def test_empty_input_yields_undefined_not_fabricated_metrics():
    metrics = binary_metrics([])
    assert metrics["total_labels"] == 0
    assert metrics["accuracy_decisive"] is None
    assert metrics["accuracy_strict"] is None
    assert metrics["coverage"] is None
    assert metrics["uncertain_rate"] is None
    assert metrics["classes"]["occupied"]["precision"] is None
    assert metrics["classes"]["free"]["f1"] is None


def test_perfect_and_fully_wrong_predictions():
    perfect = binary_metrics(records(("occupied", "occupied"), ("free", "free")))
    assert perfect["accuracy_decisive"] == 1.0
    assert perfect["accuracy_strict"] == 1.0
    assert perfect["coverage"] == 1.0
    assert perfect["classes"]["occupied"]["f1"] == 1.0
    assert perfect["classes"]["free"]["f1"] == 1.0

    wrong = binary_metrics(records(("occupied", "free"), ("free", "occupied")))
    assert wrong["accuracy_decisive"] == 0.0
    assert wrong["accuracy_strict"] == 0.0
    assert wrong["classes"]["occupied"]["precision"] == 0.0
    assert wrong["classes"]["occupied"]["recall"] == 0.0
    assert wrong["classes"]["occupied"]["f1"] == 0.0


def test_invalid_labels_are_rejected():
    with pytest.raises(ValueError):
        binary_metrics(records(("parked", "occupied")))
    with pytest.raises(ValueError):
        binary_metrics(records(("occupied", "maybe")))
    with pytest.raises(ValueError):
        binary_metrics([{"truth": "free"}])


def test_aggregate_records_groups_by_bay():
    rows = [
        {"bay_id": "A1", "truth": "occupied", "pred": "occupied", "score": 0.9},
        {"bay_id": "A1", "truth": "free", "pred": "free", "score": 0.1},
        {"bay_id": "B2", "truth": "free", "pred": "occupied", "score": 0.8},
    ]
    aggregated = aggregate_records(rows)
    assert aggregated["overall"]["total_labels"] == 3
    assert set(aggregated["per_bay"]) == {"A1", "B2"}
    assert aggregated["per_bay"]["A1"]["total_labels"] == 2
    assert aggregated["per_bay"]["A1"]["accuracy_decisive"] == 1.0
    assert aggregated["per_bay"]["B2"]["accuracy_decisive"] == 0.0
    assert list(aggregated["per_bay"]) == ["A1", "B2"], "bays are sorted for stable reports"


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("occupied", "occupied"),
        (" Occupied ", "occupied"),
        ("free", "free"),
        ("unlabeled", "unlabeled"),
        ("IGNORE", "unlabeled"),
        ("unknown", "unlabeled"),
        ("", "unlabeled"),
        (None, "unlabeled"),
    ],
)
def test_normalise_label(raw, expected):
    assert _normalise_label(raw) == expected


def test_normalise_label_rejects_unknown_words():
    for bad in ("parked", "empty", "1", "partially occupied"):
        with pytest.raises(ValueError):
            _normalise_label(bad)


def build_report(records_for_report, *, synthetic=True, warnings=()):
    aggregated = aggregate_records(records_for_report)
    return {
        "generated_at": "2026-01-01T00:00:00+00:00",
        "camera_id": "cam",
        "camera_name": "Test Lot",
        "camera_synthetic": synthetic,
        "dataset_notes": "Hand labels for unit test.",
        "kind": "video",
        "smoothing": "on",
        "baseline_used": True,
        "frames_evaluated": 2,
        "bay_labels_evaluated": len(records_for_report),
        "metrics": aggregated,
        "per_bay": aggregated["per_bay"],
        "warnings": list(warnings),
        "reproduce_command": "python -m parksense evaluate --camera cam --labels labels.json",
    }


def test_report_markdown_contains_warning_metrics_matrix_and_command():
    rows = [
        {"bay_id": "A1", "truth": "occupied", "pred": "occupied", "score": 0.9},
        {"bay_id": "A1", "truth": "free", "pred": "uncertain", "score": 0.5},
        {"bay_id": "B1", "truth": "free", "pred": "free", "score": 0.1},
    ]
    markdown = report_markdown(
        build_report(rows, synthetic=True, warnings=["One label skipped."])
    )
    assert "# Evaluation report" in markdown
    assert "Synthetic data warning" in markdown
    assert "not" in markdown and "measurement of real-world parking-lot accuracy" in markdown
    assert "| Accuracy (decisive predictions only) | 1.000 |" in markdown
    assert "| Strict accuracy (uncertain counted wrong) | 0.667 |" in markdown
    assert "| Coverage (decisive / all labels) | 0.667 |" in markdown
    assert "| Ground truth \\ Predicted | occupied | free | uncertain |" in markdown
    assert "| occupied | 1 | 0 | 0 |" in markdown
    assert "| free | 0 | 1 | 1 |" in markdown
    assert "| A1 | 2 | 1.000 | 0.500 | 0.500 | 1.000 / 1.000 | 1 |" in markdown
    assert "| B1 |" in markdown
    assert "## Warnings" in markdown and "One label skipped." in markdown
    assert "python -m parksense evaluate --camera cam --labels labels.json" in markdown


def test_report_markdown_omits_synthetic_warning_for_real_cameras():
    rows = [{"bay_id": "A1", "truth": "free", "pred": "free", "score": 0.0}]
    markdown = report_markdown(build_report(rows, synthetic=False))
    assert "Synthetic data warning" not in markdown
    assert "| Bay | Labels |" in markdown
    assert "n/a" in markdown, "precision for a class with no positives is shown as n/a"
