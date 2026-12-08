"""ClearScribe web app (Flask): record mode with glossary review, and an English pronunciation tutor.

Run:  python -m clearscribe_app.app    then open http://127.0.0.1:5001
"""

import io
import os
import tempfile
import threading
import uuid
from collections import OrderedDict
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_file

from clearscribe.audio import load_audio
from clearscribe.glossary import GlossaryError, parse_glossary

from . import config
from .review import transcribe
from .speech import recognize
from .tutor import PRACTICE, assess


def create_app(asr_loader=None, translator=None, synthesizer=None) -> Flask:
    """The three back ends are injectable for tests; by default they load the real models."""
    if asr_loader is None:
        from .speech import get_asr_model as asr_loader
    if translator is None:
        from .translate import Translator
        translator = Translator()
    if synthesizer is None:
        from .tts import Synthesizer
        synthesizer = Synthesizer()

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_MB * 1024 * 1024

    clips = OrderedDict()  # clip id -> WAV bytes
    clips_lock = threading.Lock()

    class BadRequest(Exception):
        pass

    @app.errorhandler(BadRequest)
    def bad_request(exc):
        return jsonify({"error": str(exc)}), 400

    @app.errorhandler(413)
    def too_large(_):
        return jsonify({"error": f"The file is larger than {config.MAX_UPLOAD_MB} MB."}), 413

    # ---------- request helpers ----------
    def read_wave():
        upload = request.files.get("audio")
        if upload is None or not upload.filename:
            raise BadRequest("Record or choose an audio file first.")
        ext = Path(upload.filename).suffix.lower() or ".wav"
        if ext not in config.ALLOWED_EXTENSIONS:
            raise BadRequest(f"Unsupported file type {ext}; use "
                             f"{', '.join(sorted(config.ALLOWED_EXTENSIONS))}.")
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            upload.save(tmp)
        try:
            return load_audio(tmp.name)
        except Exception as exc:  # unreadable or corrupt audio
            raise BadRequest(f"Could not read the audio ({exc}).")
        finally:
            os.unlink(tmp.name)

    def payload():
        return (request.get_json(silent=True) if request.is_json else request.form) or {}

    def language(data, allow_english=True):
        lang = data.get("lang", config.DEFAULT_LANGUAGE)
        if lang == "en" and allow_english:
            return None
        if lang not in config.LANGUAGES:
            raise BadRequest(f"Unsupported language {lang!r}.")
        return lang

    # ---------- pages ----------
    @app.get("/")
    def index():
        return render_template("index.html", max_terms=config.MAX_GLOSSARY_TERMS)

    @app.get("/api/config")
    def api_config():
        return jsonify({
            "asr_model": config.ASR_MODEL,
            "languages": [lang.to_dict() for lang in config.LANGUAGES.values()],
            "default_language": config.DEFAULT_LANGUAGE,
            "max_terms": config.MAX_GLOSSARY_TERMS,
            "practice": PRACTICE,
            "accept": ",".join(sorted(config.ALLOWED_EXTENSIONS)),
        })

    # ---------- record mode ----------
    @app.post("/api/transcribe")
    def api_transcribe():
        """Transcript with flagged words, replacement options and glossary suggestions."""
        data = payload()
        try:
            terms = parse_glossary(data.get("glossary", ""))
        except GlossaryError as exc:
            raise BadRequest(str(exc))
        wave = read_wave()
        return jsonify(transcribe(wave, terms, asr_loader(), config.GLOSSARY_BOOST))

    @app.post("/api/translate")
    def api_translate():
        """Translate English sentences (the reviewed transcript, a practice sentence)."""
        data = payload()
        lang = language(data, allow_english=False)
        texts = data.get("texts")
        if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
            raise BadRequest("texts must be a list of strings.")
        if len(texts) > 500 or sum(map(len, texts)) > 50_000:
            raise BadRequest("Too much text to translate at once.")
        keep = data.get("keep") or []  # glossary words to carry through untranslated
        if not isinstance(keep, list) or len(keep) > config.MAX_GLOSSARY_TERMS \
                or not all(isinstance(k, str) and len(k) <= 60 for k in keep):
            raise BadRequest("keep must be a short list of glossary words.")
        return jsonify({"language": config.LANGUAGES[lang].to_dict(),
                        "translations": translator.translate(texts, lang, keep=keep)})

    # ---------- learning mode ----------
    @app.post("/api/speak")
    def api_speak():
        """English speech for the tutor's "listen" button."""
        import soundfile as sf

        text = str(payload().get("text", "")).strip()
        if not text:
            raise BadRequest("Nothing to speak.")
        if len(text) > 300:
            raise BadRequest("Listen to one sentence at a time.")
        wave, rate = synthesizer.speak(text)
        if wave.size == 0:
            raise BadRequest("The voice cannot pronounce this text.")
        buf = io.BytesIO()
        sf.write(buf, wave, rate, format="WAV", subtype="PCM_16")
        clip_id = uuid.uuid4().hex[:16]
        with clips_lock:
            clips[clip_id] = buf.getvalue()
            while len(clips) > config.MAX_CLIPS:
                clips.popitem(last=False)
        return jsonify({"url": f"/api/clips/{clip_id}.wav"})

    @app.get("/api/clips/<clip_id>.wav")
    def api_clip(clip_id):
        with clips_lock:
            data = clips.get(clip_id)
        if data is None:
            abort(404, description="This audio has expired; press Listen again.")
        return send_file(io.BytesIO(data), mimetype="audio/wav")

    @app.post("/api/practice")
    def api_practice():
        data = payload()
        lang = language(data)
        target = str(data.get("target", "")).strip()
        if not target:
            raise BadRequest("Choose or type a sentence to practise.")
        if len(target) > 300:
            raise BadRequest("Practise one sentence at a time (up to 300 characters).")
        wave = read_wave()
        result = assess(target, recognize(wave, asr_loader()))
        if lang:
            result["meaning"] = translator.translate([target], lang)[0]
            result["language"] = config.LANGUAGES[lang].to_dict()
        return jsonify(result)

    return app


if __name__ == "__main__":
    create_app().run(host=os.environ.get("HOST", "127.0.0.1"),
                     port=int(os.environ.get("PORT", 5001)), debug=False)
