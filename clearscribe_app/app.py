"""ClearScribe web app (Flask): live or uploaded recordings, glossary review, error flags, LLM help.

Run:  python -m clearscribe_app.app    then open http://127.0.0.1:5001
"""

import os
import tempfile
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request

from clearscribe.audio import load_audio
from clearscribe.glossary import GlossaryError, parse_glossary

from . import config
from . import risk
from .live import LiveSession, LiveSessions
from .llm import LLMCorrector, segments_from_transcript
from .review import transcribe

EXAMPLES_DIR = Path(__file__).resolve().parent / "static" / "examples"
EXAMPLES = [  # LibriSpeech test-clean (CC BY 4.0), as in the Group 9 app
    {"file": "librispeech_clean.flac", "label": "Clean speech"},
    {"file": "librispeech_white_noise_5dB.flac", "label": "Same speech, white noise at 5 dB"},
]
EXAMPLE_GLOSSARY = "Lady Vavasour, Talmash"
LIVE_CHUNK_BYTES = 2 * 16000 * 30   # at most 30 s of 16-bit 16 kHz audio per request


def create_app(asr_loader=None, translator=None, corrector=None) -> Flask:
    """The back ends are injectable for tests; by default they load the real models."""
    if asr_loader is None:
        from .speech import get_asr_model as asr_loader
    if translator is None:
        from .translate import Translator
        translator = Translator()
    if corrector is None:
        corrector = LLMCorrector()

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_MB * 1024 * 1024
    live_sessions = LiveSessions()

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

    def language(data):
        lang = data.get("lang", config.DEFAULT_LANGUAGE)
        if lang not in config.LANGUAGES:
            raise BadRequest(f"Unsupported language {lang!r}.")
        return lang

    def glossary_options(data):
        try:
            terms = parse_glossary(data.get("glossary", ""))
        except GlossaryError as exc:
            raise BadRequest(str(exc))
        mode = data.get("mode", "apply")
        if mode not in ("apply", "suggest"):
            raise BadRequest("mode must be apply or suggest.")
        aggressive = str(data.get("aggressive", "")).lower() in ("1", "true", "on", "yes")
        return terms, mode, aggressive

    def live_session(sid):
        session = live_sessions.get(sid)
        if session is None:
            raise BadRequest("This live recording has ended or expired; start a new one.")
        return session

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
            "accept": ",".join(sorted(config.ALLOWED_EXTENSIONS)),
            "flag_threshold": config.FLAG_THRESHOLD,
            "likely_wrong": config.LIKELY_WRONG,
            "min_flag_threshold": config.MIN_FLAG_THRESHOLD,
            "risk_model": "detector" if risk.available() else "confidence",
            "llm": {"enabled": corrector.enabled, "description": corrector.describe()},
            "examples": [{**e, "url": f"/static/examples/{e['file']}"} for e in EXAMPLES
                         if (EXAMPLES_DIR / e["file"]).is_file()],
            "example_glossary": EXAMPLE_GLOSSARY,
        })

    # ---------- uploaded recordings ----------
    @app.post("/api/transcribe")
    def api_transcribe():
        """Transcript with flagged words, replacement options and glossary suggestions."""
        data = payload()
        terms, mode, aggressive = glossary_options(data)
        wave = read_wave()
        return jsonify(transcribe(wave, terms, asr_loader(), config.GLOSSARY_BOOST, mode, aggressive))

    # ---------- live microphone ----------
    @app.post("/api/live")
    def api_live_start():
        terms, mode, aggressive = glossary_options(payload())
        try:
            session = live_sessions.open(LiveSession(terms, mode, aggressive, config.GLOSSARY_BOOST))
        except RuntimeError as exc:
            raise BadRequest(str(exc))
        return jsonify(session.result())

    @app.post("/api/live/<sid>/audio")
    def api_live_audio(sid):
        """Raw 16-bit little-endian mono PCM at 16 kHz; ?final=1 transcribes the rest and ends it."""
        session = live_session(sid)
        body = request.get_data(cache=False)
        if len(body) > LIVE_CHUNK_BYTES or len(body) % 2:
            raise BadRequest("Send at most 30 s of 16-bit audio at a time.")
        final = request.args.get("final") in ("1", "true")
        with session.lock:
            try:
                session.add(np.frombuffer(body, dtype="<i2").astype(np.float32) / 32768.0)
            except ValueError as exc:
                raise BadRequest(str(exc))
            session.process(asr_loader(), final=final, max_segments=2)
            result = session.result()
        if final:
            live_sessions.close(sid)
        return jsonify(result)

    @app.delete("/api/live/<sid>")
    def api_live_cancel(sid):
        live_sessions.close(sid)
        return jsonify({"closed": True})

    # ---------- LLM correction ----------
    @app.post("/api/llm")
    def api_llm():
        """Ask the LLM about the flagged words of the reviewed transcript (as the page now shows it)."""
        if not corrector.enabled:
            raise BadRequest("LLM correction is not configured on this server.")
        data = request.get_json(silent=True) or {}
        words, segments = data.get("words"), data.get("segments")
        glossary = data.get("glossary") or []
        if not isinstance(words, list) or not isinstance(segments, list) or len(words) > 20_000 \
                or not all(isinstance(w, dict) for w in words) or not all(isinstance(s, dict) for s in segments):
            raise BadRequest("words and segments must be lists.")
        if not isinstance(glossary, list) or len(glossary) > config.MAX_GLOSSARY_TERMS \
                or not all(isinstance(g, str) and len(g) <= 60 for g in glossary):
            raise BadRequest("glossary must be a short list of terms.")
        try:
            threshold = min(max(float(data.get("threshold", config.FLAG_THRESHOLD)),
                                config.MIN_FLAG_THRESHOLD), 0.9)
            segs, where = segments_from_transcript(words, segments, threshold)
        except (TypeError, ValueError, KeyError):
            raise BadRequest("Bad transcript.")
        fixes = corrector.correct(segs, glossary)
        return jsonify({
            "fixes": [{"i": where[(f["seg"], f["i"])], "old": f["old"].lower(), "new": f["new"].lower(),
                       "source": f["source"]} for f in fixes],
            "asked": sum(len(s["flags"]) for s in segs),
            "status": corrector.describe(),
        })

    @app.post("/api/translate")
    def api_translate():
        """Translate the reviewed transcript's English sentences."""
        data = payload()
        lang = language(data)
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

    return app


if __name__ == "__main__":
    create_app().run(host=os.environ.get("HOST", "127.0.0.1"),
                     port=int(os.environ.get("PORT", 5001)), debug=False)
