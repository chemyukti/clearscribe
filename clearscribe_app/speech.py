"""English speech recognition with the noise-robust wav2vec 2.0 model (loaded once per process).

Decoding, alignment and review are in ``review.py``; ``tidy`` makes a segment read like a sentence.
"""

import re
import threading

from clearscribe.asr import SpeechModel

from .config import ASR_MODEL, DEVICE

_model = None
_lock = threading.Lock()


def get_asr_model() -> SpeechModel:
    """Load the speech model once per process."""
    global _model
    with _lock:
        if _model is None:
            _model = SpeechModel(ASR_MODEL, device=DEVICE)
        return _model


QUESTION_STARTS = {"what", "where", "when", "why", "who", "whom", "whose", "which", "how", "is", "are",
                   "am", "was", "were", "do", "does", "did", "can", "could", "will", "would", "shall",
                   "should", "may", "might", "have", "has"}


def tidy(text: str) -> str:
    """Make lower-case ASR output read like a sentence (and translate better)."""
    text = re.sub(r"\bi\b", "I", text.strip().lower())
    if not text:
        return ""
    mark = "?" if text.split()[0] in QUESTION_STARTS else "."
    return text[0].upper() + text[1:] + mark
