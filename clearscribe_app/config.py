"""ClearScribe settings. Every model ID can be overridden with an environment variable."""

import os
from dataclasses import dataclass
from pathlib import Path

from clearscribe.config import GLOSSARY_BOOST, MAX_GLOSSARY_TERMS  # noqa: F401  (same glossary rules)

# English speech recognition: noise-robust wav2vec 2.0 base, fine-tuned on LibriSpeech 960 h.
ASR_MODEL = os.environ.get("CLEARSCRIBE_APP_ASR_MODEL", "kumargulshan/wav2vec2-base-ls960-noise-robust")

# Device for every model: "cpu" or "cuda". Empty means cuda when available, else cpu.
# The ZeroGPU Space sets "cpu": there CUDA only exists inside GPU-scheduled functions.
DEVICE = os.environ.get("CLEARSCRIBE_APP_DEVICE") or None

# Word-error detector (risk.py) and the LibriSpeech 3-gram unigram table it reads. The table is
# downloaded by download_models.py into the data folder.
DATA_DIR = Path(os.environ.get("CLEARSCRIBE_APP_DATA_DIR") or Path.home() / ".cache" / "clearscribe")
DETECTOR_FILE = Path(__file__).resolve().parent / "assets" / "error_detector.npz"
UNIGRAM_FILE = Path(os.environ.get("CLEARSCRIBE_APP_UNIGRAMS") or DATA_DIR / "librispeech-3gram-unigrams.tsv")


@dataclass(frozen=True)
class Language:
    code: str
    name: str
    native: str
    mt_model: str    # English -> language (MarianMT / OPUS-MT)
    rtl: bool = False

    def to_dict(self):
        return {"code": self.code, "name": self.name, "native": self.native, "rtl": self.rtl}


# OPUS-MT en-mr and en-ur were tried and left out: they dropped or garbled whole sentences.
ALL_LANGUAGES = {
    lang.code: lang for lang in (
        Language("hi", "Hindi", "हिन्दी", "Helsinki-NLP/opus-mt-en-hi"),
        Language("fr", "French", "Français", "Helsinki-NLP/opus-mt-en-fr"),
        Language("de", "German", "Deutsch", "Helsinki-NLP/opus-mt-en-de"),
        Language("es", "Spanish", "Español", "Helsinki-NLP/opus-mt-en-es"),
    )
}

# CLEARSCRIBE_APP_LANGUAGES=hi,fr limits the languages offered (and downloaded by download_models.py).
_enabled = [c.strip() for c in os.environ.get("CLEARSCRIBE_APP_LANGUAGES", "").split(",") if c.strip()]
LANGUAGES = {c: ALL_LANGUAGES[c] for c in _enabled if c in ALL_LANGUAGES} or dict(ALL_LANGUAGES)
DEFAULT_LANGUAGE = os.environ.get("CLEARSCRIBE_APP_DEFAULT_LANGUAGE", "hi")
if DEFAULT_LANGUAGE not in LANGUAGES:
    DEFAULT_LANGUAGE = next(iter(LANGUAGES))

# A new segment starts after a pause this long, or after this many words.
SEGMENT_PAUSE_SECONDS = float(os.environ.get("CLEARSCRIBE_APP_SEGMENT_PAUSE", 0.6))
SEGMENT_MAX_WORDS = int(os.environ.get("CLEARSCRIBE_APP_SEGMENT_MAX_WORDS", 24))

# Words whose error risk is at least this are flagged for review (the page has a slider, 0.1-0.9);
# at least max(this, LIKELY_WRONG) they are shown as likely wrong. Replacement options are prepared
# for every word at or above the slider's lowest setting.
FLAG_THRESHOLD = float(os.environ.get("CLEARSCRIBE_APP_FLAG_THRESHOLD", 0.5))
LIKELY_WRONG = 0.7
MIN_FLAG_THRESHOLD = 0.1

# Prediction = average per-frame agreement of the audio with a glossary word or replacement,
# compared with what was heard (1.0 = at least as likely). See review.py.
GLOSSARY_INTEGRATE = float(os.environ.get("CLEARSCRIBE_APP_GLOSSARY_INTEGRATE", 0.6))  # written in
GLOSSARY_SUGGEST = float(os.environ.get("CLEARSCRIBE_APP_GLOSSARY_SUGGEST", 0.4))     # left for review
MAX_ALTERNATIVES = 4
MIN_ALTERNATIVE = 0.4
REPLAY_PADDING_SECONDS = 1.0

MAX_UPLOAD_MB = int(os.environ.get("CLEARSCRIBE_APP_MAX_UPLOAD_MB", 50))
ALLOWED_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3"}
