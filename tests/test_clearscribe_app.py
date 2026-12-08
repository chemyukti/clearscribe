import io

import numpy as np
import pytest
import soundfile as sf

from clearscribe.decoder import Word, beam_decode
from clearscribe.glossary import parse_glossary
from conftest import FRAME_SECONDS, NEELADRI_FRAMES, VOCAB, FakeModel, frames_to_log_probs, spell
from clearscribe_app.align import align_words, path_score
from clearscribe_app.app import create_app
from clearscribe_app.review import alternatives, transcribe
from clearscribe_app.speech import tidy
from clearscribe_app.translate import Translator, shield, unshield
from clearscribe_app.tutor import assess


def wav_bytes(seconds=1.0):
    buf = io.BytesIO()
    sf.write(buf, np.zeros(int(16000 * seconds), dtype=np.float32), 16000, format="WAV")
    buf.seek(0)
    return buf


class FakeTranslator:
    def translate(self, texts, lang, keep=()):
        return [f"[{lang}] {t}" if t else "" for t in texts]


class FakeSynthesizer:
    def speak(self, text):
        return np.sin(np.linspace(0, 100, 1600)).astype(np.float32) * 0.1, 16000


@pytest.fixture
def client():
    model = FakeModel(NEELADRI_FRAMES)
    return create_app(asr_loader=lambda: model, translator=FakeTranslator(),
                      synthesizer=FakeSynthesizer()).test_client()


# ---------- alignment ----------
def test_alignment_puts_words_on_their_emitting_frames():
    # each character is held for 3 frames, but only clearly emitted on the last one
    frames = []
    for ch in "HI|THERE":
        frames += [{ch: 0.02}, {ch: 0.02}, ch, "-"]
    lp = frames_to_log_probs(frames)
    words = beam_decode(lp, VOCAB, FRAME_SECONDS).words
    assert [w.text for w in words] == ["HI", "THERE"]
    aligned = align_words(words, lp, VOCAB, FRAME_SECONDS)
    assert [w.text for w in aligned] == ["HI", "THERE"]
    assert all(w.confidence > 0.9 for w in aligned)
    assert aligned[0].start == pytest.approx(2 * FRAME_SECONDS)


def test_path_score_prefers_the_spoken_text():
    lp = frames_to_log_probs(spell("ROAD"))
    road = path_score(lp, [VOCAB.labels.index(c) for c in "ROAD"], VOCAB.blank_id)
    rod = path_score(lp, [VOCAB.labels.index(c) for c in "ROD"], VOCAB.blank_id)
    assert road > rod
    assert path_score(lp[:2], [VOCAB.labels.index(c) for c in "ROAD"], VOCAB.blank_id) is None


# ---------- record mode ----------
def test_glossary_word_is_integrated_by_prediction():
    result = transcribe(np.zeros(16000, np.float32), parse_glossary("Neeladri Road\nKolkata"),
                        FakeModel(NEELADRI_FRAMES), boost=1.5)
    assert " ".join(w["text"] for w in result["words"]) == "we met near neela road"
    (match,) = result["glossary_matches"]
    assert match["suggested_text"] == "Neeladri Road"
    assert match["standard_text"] == "neela road"
    assert match["status"] == "integrated" and match["prediction"] >= 0.6
    status = {t["term"]: t["status"] for t in result["terms"]}
    assert status == {"Neeladri Road": "integrated", "Kolkata": "not_heard"}


def test_no_glossary_means_no_matches():
    result = transcribe(np.zeros(16000, np.float32), [], FakeModel(NEELADRI_FRAMES), boost=1.5)
    assert result["glossary_matches"] == [] and result["terms"] == []
    assert result["segments"] == [{"start": result["words"][0]["start"], "end": result["words"][-1]["end"],
                                   "first": 0, "last": 5}]


def test_flagged_word_gets_model_and_glossary_alternatives():
    # "CAT" where the A is uncertain (U nearly as likely)
    frames = spell("THE ") + ["C", "-", {"A": 0.45, "U": 0.4}, "-", "T", "-"]
    lp = frames_to_log_probs(frames)
    words = align_words(beam_decode(lp, VOCAB, FRAME_SECONDS).words, lp, VOCAB, FRAME_SECONDS)
    cat = words[-1]
    assert cat.text == "CAT" and cat.confidence < 0.5
    options = alternatives(cat, lp, VOCAB, FRAME_SECONDS, parse_glossary("Cut\nZebra"))
    texts = [o["text"] for o in options]
    assert "cut" in texts or "Cut" in texts
    assert "Zebra" not in texts
    assert all(0 < o["prediction"] <= 1 for o in options)


def test_transcribe_endpoint(client):
    res = client.post("/api/transcribe", content_type="multipart/form-data",
                      data={"audio": (wav_bytes(), "talk.wav"), "glossary": "Neeladri Road"})
    assert res.status_code == 200
    data = res.get_json()
    assert data["glossary_matches"][0]["suggested_text"] == "Neeladri Road"


def test_transcribe_validation(client):
    too_many = "\n".join(f"Name{chr(65 + i)}" for i in range(21))
    res = client.post("/api/transcribe", content_type="multipart/form-data",
                      data={"audio": (wav_bytes(), "a.wav"), "glossary": too_many})
    assert res.status_code == 400 and "at most 20" in res.get_json()["error"]
    res = client.post("/api/transcribe", content_type="multipart/form-data",
                      data={"audio": (io.BytesIO(b"x"), "notes.txt")})
    assert res.status_code == 400
    res = client.post("/api/transcribe", content_type="multipart/form-data",
                      data={"audio": (io.BytesIO(b"not audio"), "a.wav")})
    assert res.status_code == 400 and "Could not read" in res.get_json()["error"]


def test_translate_endpoint(client):
    res = client.post("/api/translate", json={"lang": "hi", "texts": ["Hello.", ""]})
    assert res.get_json()["translations"] == ["[hi] Hello.", ""]
    assert client.post("/api/translate", json={"lang": "xx", "texts": ["a"]}).status_code == 400
    assert client.post("/api/translate", json={"lang": "hi", "texts": "a"}).status_code == 400


# ---------- learning mode ----------
def W(text, start, conf=0.95):
    return Word(text, start, start + 0.2, conf)


def test_assess_marks_each_word():
    heard = [W("WHERE", 0), W("IS", 0.3, 0.3), W("TEE", 0.6), W("STATION", 0.9), W("PLEASE", 1.2)]
    result = assess("Where is the railway station?", heard)
    status = [(w["word"], w["status"]) for w in result["words"]]
    assert status == [("Where", "correct"), ("is", "unclear"), ("the", "close"), ("railway", "missed"),
                      ("station?", "correct")]
    assert [x["text"] for x in result["extra"]] == ["please"]
    assert 0 < result["score"] < 100
    assert '"railway"' in result["feedback"]


def test_assess_perfect_and_silent():
    words = [W(t, i * 0.3) for i, t in enumerate(["THANK", "YOU", "VERY", "MUCH"])]
    assert assess("Thank you very much.", words)["score"] == 100
    silent = assess("Thank you very much.", [])
    assert silent["score"] == 0 and "couldn't hear" in silent["feedback"]


def test_practice_speak_and_clip(client):
    res = client.post("/api/practice", content_type="multipart/form-data",
                      data={"audio": (wav_bytes(), "p.wav"), "target": "We met near Neeladri Road.",
                            "lang": "fr"})
    data = res.get_json()
    assert res.status_code == 200
    assert [w["status"] for w in data["words"]][:3] == ["correct", "correct", "correct"]
    assert data["meaning"] == "[fr] We met near Neeladri Road."

    url = client.post("/api/speak", json={"text": "Hello"}).get_json()["url"]
    clip = client.get(url)
    assert clip.status_code == 200 and clip.mimetype == "audio/wav"
    assert client.post("/api/speak", json={"text": ""}).status_code == 400
    assert client.get("/api/clips/nope.wav").status_code == 404


def test_pages(client):
    assert b"ClearScribe" in client.get("/").data
    cfg = client.get("/api/config").get_json()
    assert cfg["asr_model"] == "kumargulshan/wav2vec2-base-ls960-noise-robust"
    assert cfg["max_terms"] == 20 and cfg["practice"]


def test_shield_keeps_glossary_names():
    text, names = shield("We met Aniruddha near Neeladri Road.", ["Neeladri Road", "Aniruddha", "Kolkata"])
    assert text == "We met 202 near 101." and names == {"101": "Neeladri Road", "202": "Aniruddha"}
    assert unshield("हम 202 के पास 101 मिले.", names) == "हम Aniruddha के पास Neeladri Road मिले."
    assert unshield("हम मिले.", names) == "हम मिले. (Neeladri Road, Aniruddha)"
    assert shield("Plain text", ["Kolkata"]) == ("Plain text", {})
    # the Hindi model can write 202 as २०२, or glue a garbled next word onto it ("202NT")
    assert unshield("हम 202NT १०१ कल मिले.", names) == "हम Aniruddha Neeladri Road कल मिले."
    assert shield("We met Aniruddha.", ["Aniruddha"], first=1001) == ("We met 1001.", {"1001": "Aniruddha"})


def test_lost_glossary_name_is_translated_again():
    class Garbling(Translator):
        def translate(self, texts, lang, keep=()):
            if keep:
                return super().translate(texts, lang, keep)
            return [t.replace("202", "102") for t in texts]  # mangles the first placeholder set only

    out = Garbling().translate(["We met Aniruddha near Neeladri Road."], "hi", keep=["Neeladri Road", "Aniruddha"])
    assert out == ["We met Aniruddha near Neeladri Road."]


def test_tidy():
    assert tidy("where is the station") == "Where is the station?"
    assert tidy("i think i'm late") == "I think I'm late."
    assert tidy("") == ""
