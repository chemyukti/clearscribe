"""Download everything ClearScribe uses, so the app can run offline afterwards:
the speech and translation models (Hugging Face cache) and the unigram table of the word-error
detector (OpenSLR 11, see risk.py).

    python -m clearscribe_app.download_models
"""

from transformers import MarianMTModel, MarianTokenizer, Wav2Vec2ForCTC, Wav2Vec2Processor

from . import config
from .risk import download_unigrams


def main():
    print("speech recognition:", config.ASR_MODEL)
    Wav2Vec2Processor.from_pretrained(config.ASR_MODEL)
    Wav2Vec2ForCTC.from_pretrained(config.ASR_MODEL)
    print("word-error detector, unigram table:", config.UNIGRAM_FILE)
    if not download_unigrams():
        print("  not downloaded: words are flagged by confidence instead of the detector")
    for lang in config.LANGUAGES.values():
        print(f"translation ({lang.name}):", lang.mt_model)
        MarianTokenizer.from_pretrained(lang.mt_model)
        MarianMTModel.from_pretrained(lang.mt_model)


if __name__ == "__main__":
    main()
