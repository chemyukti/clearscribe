"""ClearScribe settings. Every model ID can be overridden with an environment variable."""

import os
from dataclasses import dataclass

from clearscribe.config import GLOSSARY_BOOST, MAX_GLOSSARY_TERMS  # noqa: F401  (same glossary rules)

# English speech recognition: noise-robust wav2vec 2.0 base, fine-tuned on LibriSpeech 960 h.
ASR_MODEL = os.environ.get("CLEARSCRIBE_APP_ASR_MODEL", "kumargulshan/wav2vec2-base-ls960-noise-robust")

# Device for every model: "cpu" or "cuda". Empty means cuda when available, else cpu.
# The ZeroGPU Space sets "cpu": there CUDA only exists inside GPU-scheduled functions.
DEVICE = os.environ.get("CLEARSCRIBE_APP_DEVICE") or None

# English voice for the tutor's "listen" button.
ENGLISH_TTS_MODEL = os.environ.get("CLEARSCRIBE_APP_ENGLISH_TTS", "facebook/mms-tts-eng")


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

# Words whose confidence (least certain character) is below this are flagged for review.
LOW_CONFIDENCE = float(os.environ.get("CLEARSCRIBE_APP_LOW_CONFIDENCE", 0.5))

# Prediction = average per-frame agreement of the audio with a glossary word or replacement,
# compared with what was heard (1.0 = at least as likely). See review.py.
GLOSSARY_INTEGRATE = float(os.environ.get("CLEARSCRIBE_APP_GLOSSARY_INTEGRATE", 0.6))  # written in
GLOSSARY_SUGGEST = float(os.environ.get("CLEARSCRIBE_APP_GLOSSARY_SUGGEST", 0.4))     # left for review
MAX_ALTERNATIVES = 4
MIN_ALTERNATIVE = 0.4
REPLAY_PADDING_SECONDS = 1.0

MAX_UPLOAD_MB = int(os.environ.get("CLEARSCRIBE_APP_MAX_UPLOAD_MB", 50))
ALLOWED_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3"}

# Synthesized clips are kept in memory for playback; the oldest are dropped first.
MAX_CLIPS = 64
