"""Shared exceptions and result data structures."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


class GraderError(Exception):
    """Base class for expected, user-facing errors (messages say what to do next)."""


class ImageLoadError(GraderError):
    """The image could not be read or is unusable."""


class ConfigError(GraderError):
    """Configuration or layout is malformed."""


class RegistrationError(GraderError):
    """The sheet could not be located/rectified (markers missing, photo too small...)."""


class AnswerKeyError(GraderError):
    """The answer key is malformed or does not fit the layout."""


@dataclass
class Flag:
    """Something a human should know about.  severity: info | warning | review | error.

    ``review`` means the grade for this sheet/question may be wrong and a person should look.
    """
    code: str
    severity: str
    message: str
    question: Optional[int] = None


@dataclass
class QuestionReading:
    question: int
    status: str                    # answered | blank | multiple | ambiguous
    answer: Optional[str]          # letter (tentative if status == "ambiguous")
    marked: List[str]              # all letters at/above the mark threshold
    fills: List[float]             # fill ratio per option (0..1)
    correct: Optional[bool] = None   # None when the question is not keyed
    points: float = 0.0
    overridden: bool = False


@dataclass
class IdReading:
    digits: str                    # '?' where a column could not be read
    valid: bool
    column_status: List[str] = field(default_factory=list)


@dataclass
class Registration:
    found: bool
    px_per_mm_source: Optional[float] = None
    marker_centres: Optional[List[List[float]]] = None   # TL, TR, BR, BL in the photo
    grid_matched_fraction: Optional[float] = None
    grid_shift_px: Optional[float] = None
    rotation_deg: Optional[float] = None


@dataclass
class SheetResult:
    file: str
    status: str                    # graded | needs_review | failed
    student_id: Optional[str]
    score: Optional[float]
    max_score: Optional[float]
    percent: Optional[float]
    questions: List[QuestionReading]
    id_reading: Optional[IdReading]
    registration: Registration
    flags: List[Flag] = field(default_factory=list)

    @property
    def review_flags(self) -> List[Flag]:
        return [f for f in self.flags if f.severity in ("review", "error")]

    def answer_string(self) -> str:
        """One character per question: letter, '-' blank, '*' multiple, '?' ambiguous."""
        out = []
        for q in self.questions:
            out.append({"answered": q.answer or "-", "blank": "-", "multiple": "*",
                        "ambiguous": "?"}[q.status])
        return "".join(out)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
