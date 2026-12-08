"""English speech recognition with the noise-robust wav2vec 2.0 model.

Reuses ClearScribe's chunked scoring and CTC beam decoder; the decoded words are then re-timed by
forced alignment (see ``align.py``) so every word has an accurate timestamp and confidence.
"""

import re
import threading

from clearscribe.asr import SpeechModel
from clearscribe.decoder import beam_decode

from .align import align_words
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


def recognize(wave, model) -> list:
    """Words (decoder ``Word`` objects, upper case) with timings and confidences."""
    scores = model.score(wave)
    words = beam_decode(scores.log_probs, scores.vocab, scores.frame_seconds).words
    return align_words(words, scores.log_probs, scores.vocab, scores.frame_seconds)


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
