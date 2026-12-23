"""Download everything ClearScribe uses, so the app can run offline afterwards:
the speech and translation models (Hugging Face cache), the unigram table of the word-error
detector (OpenSLR 11, see risk.py), and the Group 9 noise banks and audio demo (a Hugging Face dataset,
see noise.py).

    python -m clearscribe_app.download_models
"""

from transformers import MarianMTModel, MarianTokenizer, Wav2Vec2ForCTC, Wav2Vec2Processor

from . import config
from . import noise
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
    print("noise banks and audio demo (dataset):", noise.ASSETS_REPO or "off")
    root = noise.assets_dir(download=True)
    noise.use_assets(root)
    if root is None:
        print("  not downloaded: only white, pink and brown noise are offered, and there is no audio demo")


if __name__ == "__main__":
    main()
