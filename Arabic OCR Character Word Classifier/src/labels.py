"""Class names, Arabic letters and the 'dot families' used for error analysis.

AHCD has 28 classes in alphabet order from alef to yeh (no hamza). Class names below are the
English transliterations used by the dataset's authors."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

AHCD_NAMES = ["alef", "beh", "teh", "theh", "jeem", "hah", "khah", "dal", "thal", "reh", "zain", "seen",
              "sheen", "sad", "dad", "tah", "zah", "ain", "ghain", "feh", "qaf", "kaf", "lam", "meem",
              "noon", "heh", "waw", "yeh"]
AHCD_LETTERS = list("ابتثجحخدذرزسشصضطظعغفقكلمنهوي")

# Letters whose isolated shapes differ (almost) only by the number/position of dots.
# A large share of CNN errors falls inside these families; the analysis reports it.
DOT_FAMILIES = [list("بتث"), list("جحخ"), list("دذ"), list("رز"), list("سش"),
                list("صض"), list("طظ"), list("عغ"), list("فق")]

assert len(AHCD_NAMES) == len(AHCD_LETTERS) == 28


def load_classes(path: Optional[str] = None) -> List[str]:
    """Letters indexed by class id. Default = AHCD. A custom JSON file looks like
    {"letters": ["ا", "ب", ...]} (one entry per class, in label order)."""
    if path is None:
        return list(AHCD_LETTERS)
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return list(data["letters"])


def family_ids(letters: List[str]) -> Dict[int, int]:
    """class index -> family id (letters without a dot-partner get a family of their own)."""
    fam_of = {ch: k for k, fam in enumerate(DOT_FAMILIES) for ch in fam}
    out, nxt = {}, len(DOT_FAMILIES)
    for i, ch in enumerate(letters):
        if ch in fam_of:
            out[i] = fam_of[ch]
        else:
            out[i] = nxt
            nxt += 1
    return out
