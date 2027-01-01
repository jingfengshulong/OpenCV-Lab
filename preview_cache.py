"""One bounded RAM-only checkpoint under the render lock (not a file cache)."""

import json
from typing import NamedTuple

import numpy as np

# Audited CPU uint8 operations: no RNG, external inputs, side masks, overlays,
# input mutation or global state. Reports for eligible measured ops are
# bounded JSON values. Check the suffix too: it reads the immutable frame.
_SAFE = frozenset(
    {
        "grayscale",
        "average",
        "median",
        "bilateral",
        "gaussian",
        "binary",
        "canny",
        "equalize",
        "clahe",
        "gamma_curve",
        "contrast",
        "invert",
        "sharpen",
        "sobel",
        "resize",
        "guided_smooth",
        "tone_curve",
        "psf_blur",
        "otsu",
        "triangle",
        "lens_correct",
        "calibrated_lens",
        "dct_restore",
        "zero_crossing",
        "local_normalize",
        "morph_reconstruct",
        "morph_prominence",
        "detail_enhance",
        "flood",
        "rotate",
    }
)


def _encode(value):
    return json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


class Plan(NamedTuple):
    token: str
    length: int
    signature: bytes


class Checkpoint(NamedTuple):
    key: Plan
    frame: np.ndarray
    details: bytes

    @property
    def payload_bytes(self):
        return (
            self.frame.nbytes
            + len(self.details)
            + len(self.key.signature)
            + len(self.key.token.encode())
        )


class PreviewCache:
    max_bytes = 8 * 1024**2
    max_metadata_bytes = 64 * 1024

    def __init__(self):
        self.entry = None

    def plan(self, token, steps, focus, preview=-1):
        # Called on validated steps. The exact serialized prefix includes every
        # nested calibration K/D value; no rounded or approximate signatures.
        at = len(steps) - 1 if focus == -1 else focus
        # Never skip the requested output, even when editing a later step.
        if preview >= 0:
            at = min(at, preview)
        if not 1 <= at < len(steps) or not all(
            s["enabled"] and s["op"] in _SAFE for s in steps
        ):
            return None
        return Plan(token, at, _encode([focus, preview, steps[:at]]))

    def load(self, key):
        if self.entry is not None and key == self.entry.key:
            # New headers and independent nested reports on every hit.
            return self.entry.frame.view(), [
                dict(d, ms=0, cached=True) for d in json.loads(self.entry.details)
            ]
        return None

    def save(self, key, frame, details):
        self.entry = None
        if frame.nbytes > self.max_bytes:
            return
        # Don't retain mutable report/parameter references from this request.
        try:
            packed = _encode([dict(d, ms=0) for d in details])
        except (TypeError, ValueError):
            return
        metadata = len(packed) + len(key.signature) + len(key.token.encode())
        if (
            metadata > self.max_metadata_bytes
            or metadata + frame.nbytes > self.max_bytes
        ):
            return
        # One contiguous immutable allocation; a view on a crop must not pin its parent.
        stored = np.frombuffer(frame.tobytes(order="C"), dtype=frame.dtype).reshape(
            frame.shape
        )
        self.entry = Checkpoint(key, stored, packed)

    def discard_source(self, token):
        if self.entry is not None and self.entry.key.token == token:
            self.entry = None
