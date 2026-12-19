"""Custom errors. Each carries a plain-language hint telling the user what to do."""


class SizerError(Exception):
    default_hint = ""

    def __init__(self, message, hint=None):
        super().__init__(message)
        self.hint = hint or self.default_hint


class CalibrationError(SizerError):
    default_hint = "Re-run calibrate.py and see docs/PLAN.md."


class ImageInputError(SizerError):
    default_hint = "Check the file path and that the file is a normal JPG/PNG photo."


class BlurError(SizerError):
    default_hint = "Hold the camera steady / use a timer, tap to focus, and retake the photo."


class LightingError(SizerError):
    default_hint = "Use bright, even, diffuse light. Avoid shadows and direct glare."


class MissingReferenceError(SizerError):
    default_hint = "Make sure the whole reference is visible, flat, sharp and not covered."


class SegmentationError(SizerError):
    default_hint = "Use a plain surface that contrasts with the produce; check outputs/<name>/mask.png."


class MultipleObjectsError(SegmentationError):
    default_hint = "Photograph ONE piece of produce, with clear space around it."


class IncompleteSegmentationError(SegmentationError):
    default_hint = "Keep the whole produce inside the frame and away from the image border."
