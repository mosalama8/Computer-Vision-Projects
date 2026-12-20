"""Metrics that need no deep-learning library: accuracy, confusion, edit distance, CER/WER."""
from __future__ import annotations

from typing import List, Sequence

import numpy as np

from .labels import family_ids


def confusion_matrix(y_true, y_pred, n_classes: int) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def per_class_report(cm: np.ndarray):
    tp = np.diag(cm).astype(float)
    precision = tp / np.maximum(cm.sum(axis=0), 1)
    recall = tp / np.maximum(cm.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return precision, recall, f1


def top_confusions(cm: np.ndarray, letters: List[str], k: int = 10):
    """The k most frequent (true -> predicted) mistakes as (true_letter, pred_letter, count)."""
    off = cm.copy()
    np.fill_diagonal(off, 0)
    order = np.argsort(off, axis=None)[::-1][:k]
    out = []
    for flat in order:
        t, p = np.unravel_index(flat, off.shape)
        if off[t, p] > 0:
            out.append((letters[t], letters[p], int(off[t, p])))
    return out


def error_breakdown(y_true, y_pred, letters: List[str]) -> dict:
    """Split the errors into 'dot-only' confusions (right shape family, wrong dots) and the rest."""
    fam = family_ids(letters)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    wrong = y_true != y_pred
    n_wrong = int(wrong.sum())
    same_family = int(sum(fam[int(t)] == fam[int(p)] for t, p in zip(y_true[wrong], y_pred[wrong])))
    return {"errors": n_wrong, "dot_only_errors": same_family,
            "dot_only_share": (same_family / n_wrong) if n_wrong else 0.0,
            "family_accuracy": float(np.mean([fam[int(t)] == fam[int(p)] for t, p in zip(y_true, y_pred)]))}


def levenshtein(a: Sequence, b: Sequence) -> int:
    """Edit distance between two sequences (characters of a string, or a list of words)."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str) -> float:
    """Character error rate: edit distance / length of the reference (spaces ignored)."""
    r, h = ref.replace(" ", ""), hyp.replace(" ", "")
    return levenshtein(r, h) / max(len(r), 1)


def wer(ref: str, hyp: str) -> float:
    """Word error rate on whitespace-separated words."""
    r, h = ref.split(), hyp.split()
    return levenshtein(r, h) / max(len(r), 1)
