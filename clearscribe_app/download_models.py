"""Download every model ClearScribe uses into the Hugging Face cache, so the app can run offline.

    python -m clearscribe_app.download_models
"""

from transformers import (AutoTokenizer, MarianMTModel, MarianTokenizer, VitsModel, Wav2Vec2ForCTC,
                          Wav2Vec2Processor)

from . import config


def main():
    print("speech recognition:", config.ASR_MODEL)
    Wav2Vec2Processor.from_pretrained(config.ASR_MODEL)
    Wav2Vec2ForCTC.from_pretrained(config.ASR_MODEL)
    print("tutor voice:", config.ENGLISH_TTS_MODEL)
    AutoTokenizer.from_pretrained(config.ENGLISH_TTS_MODEL)
    VitsModel.from_pretrained(config.ENGLISH_TTS_MODEL)
    for lang in config.LANGUAGES.values():
        print(f"translation ({lang.name}):", lang.mt_model)
        MarianTokenizer.from_pretrained(lang.mt_model)
        MarianMTModel.from_pretrained(lang.mt_model)


if __name__ == "__main__":
    main()
