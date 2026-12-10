"""Features from the Group 9 app: error detector, glossary modes, spotting, parts, live sessions, LLM."""

import numpy as np
import pytest

from clearscribe.decoder import Word
from clearscribe.glossary import parse_glossary
from conftest import FRAME_SECONDS, NEELADRI_FRAMES, VOCAB, FakeModel, frames_to_log_probs, spell
from clearscribe_app import live, llm, risk, spotting
from clearscribe_app.app import create_app
from clearscribe_app.review import _split_parts, transcribe

SILENCE = np.zeros(16000, np.float32)


# ---------- word-error detector ----------
def test_detector_matches_the_trained_model():
    # rows and probabilities computed with the original scikit-learn model
    x = np.array([[0.637, 0.0813, 0.3346, -1.2117, 7.0, 0.3831, 3.3253, -2.5341, 0.0, 0.0, 0.0108, 0.7367, 35.0, 0.0572],
                  [0.2698, 0.8752, 3.5863, -4.4118, 2.0, 0.5416, 27.5887, -4.0486, 0.0, 0.0, 0.4006, 0.5726, 23.0, -0.2689],
                  [0.041, 0.9417, 8.8153, -2.1704, 10.0, 0.3694, 13.4721, -7.0601, 1.0, 0.0, 0.8179, 0.8198, 32.0, -0.2546]])
    assert risk.Detector().predict(x) == pytest.approx([0.9041062815, 0.6649883127, 0.9243919029], abs=1e-9)


def test_unigrams_from_arpa_reads_only_the_unigrams():
    arpa = ["\\data\\", "ngram 1=4", "", "\\1-grams:", "-1.5\t<s>\t-0.3", "-2.25\tTHE\t-0.5",
            "-5.0\tVAVASOUR", "", "\\2-grams:", "-0.1\tTHE CAT"]
    assert risk.unigrams_from_arpa(arpa) == {"THE": -2.25, "VAVASOUR": -5.0}


def test_word_risk_uses_the_detector_when_its_table_is_there(monkeypatch):
    lp = frames_to_log_probs(spell("THE CAT"))
    words = [Word("THE", 0.0, 0.1, 0.99), Word("CAT", 0.12, 0.26, 0.4)]
    monkeypatch.setattr(risk, "_load", lambda: (None, None))
    assert risk.word_risk(words, lp, VOCAB, FRAME_SECONDS) == ([0.01, 0.6], "confidence")
    monkeypatch.setattr(risk, "_load", lambda: (risk.Detector(), {"THE": -1.2, "CAT": -4.0}))
    risks, kind = risk.word_risk(words, lp, VOCAB, FRAME_SECONDS)
    assert kind == "detector" and len(risks) == 2 and all(0 <= r <= 1 for r in risks)


def test_transcript_words_carry_risk_and_flags():
    result = transcribe(SILENCE, [], FakeModel(NEELADRI_FRAMES), boost=1.5)
    assert result["risk_model"] in ("detector", "confidence")
    for w in result["words"]:
        assert 0 <= w["risk"] <= 1 and w["flagged"] == (w["risk"] >= result["flag_threshold"])


# ---------- glossary modes and spotting ----------
def test_suggest_mode_leaves_every_glossary_word_for_review():
    glossary = parse_glossary("Neeladri Road")
    applied = transcribe(SILENCE, glossary, FakeModel(NEELADRI_FRAMES), 1.5, mode="apply")
    suggested = transcribe(SILENCE, glossary, FakeModel(NEELADRI_FRAMES), 1.5, mode="suggest")
    assert [m["status"] for m in applied["glossary_matches"]] == ["integrated"]
    assert [m["status"] for m in suggested["glossary_matches"]] == ["pending"]
    assert suggested["terms"][0]["status"] == "suggested" and suggested["mode"] == "suggest"
    assert any(w["diff"] for w in applied["boosted"])  # the boosted decode wrote the term


def test_aggressive_spotting_finds_a_term_run_into_the_next_word():
    frames = spell("WE MET AT SIVAJI") + [{"|": 0.3}, "-"] + spell("PARK")
    glossary = parse_glossary("Shivaji")
    plain = transcribe(SILENCE, glossary, FakeModel(frames), 1.5)
    assert plain["glossary_matches"] == []
    (m,) = transcribe(SILENCE, glossary, FakeModel(frames), 1.5, aggressive=True)["glossary_matches"]
    assert (m["standard_text"], m["suggested_text"], m["kind"], m["status"]) == \
        ("sivajipark", "Shivaji park", "spot", "integrated")


def test_spelling_variants_and_acronyms():
    assert "SIVAJI" in spotting.word_variants("SHIVAJI")
    (iit,) = parse_glossary("IIT")
    assert "I I T" in spotting.term_forms(iit)
    assert spotting.is_acronym("IIT", "IIT") and not spotting.is_acronym("Gulshan", "GULSHAN")
    (shivaji,) = parse_glossary("Shivaji")
    assert spotting.split_candidates("SIVAJIPARK", shivaji, spotting.term_forms(shivaji))
    assert spotting.spelling_distance("GOSHEN", "GULSHAN") < 0.5


def test_multi_word_change_is_split_into_parts():
    words = [Word(t, k * 0.5, k * 0.5 + 0.4, 0.9) for k, t in enumerate(["I", "MET", "GOSHEN", "COME", "TODAY"])]
    c = {"id": "g1", "a_start": 2, "a_end": 4, "terms": ["Gulshan Kumar"], "standard_text": "goshen come",
         "suggested_text": "Gulshan Kumar", "start": 1.0, "end": 1.9, "prediction": 0.8, "status": "pending"}
    parts = _split_parts(c, words)
    assert [(p["id"], p["standard_text"], p["suggested_text"]) for p in parts] == \
        [("g1.1", "goshen", "Gulshan"), ("g1.2", "come", "Kumar")]
    assert all(p["group"] == "g1" and p["n_parts"] == 2 for p in parts)
    assert parts[1]["start"] == 1.5 and parts[1]["group_text"] == ["goshen come", "Gulshan Kumar"]
    # a one-word change stays whole
    one = {**c, "a_start": 2, "a_end": 3, "standard_text": "goshen", "suggested_text": "Gulshan"}
    assert _split_parts(one, words) == [one]


# ---------- live sessions ----------
class GrowingModel:
    """A word every 0.5 s ("HELLO", then 0.3 s of silence), for as long as the audio is."""

    def score(self, wave):
        n = max(1, int(round(len(wave) / 16000 / FRAME_SECONDS)))
        unit = spell("HELLO ") + ["-"] * 13
        return FakeModel((unit * (n // len(unit) + 1))[:n]).score(None)


def test_live_session_transcribes_segments_while_recording():
    session = live.LiveSession(parse_glossary("Hello"), mode="suggest")
    model = GrowingModel()
    for _ in range(9):  # 9 s in 1 s pieces
        session.add(np.zeros(16000, np.float32))
        session.process(model)
    r = session.result()
    assert r["live"]["segments"] >= 1 and 6 <= r["live"]["transcribed"] <= 9
    assert r["live"]["partial"].startswith("hello")
    assert {w["text"] for w in r["words"]} == {"hello"}
    starts = [w["start"] for w in r["words"]]
    assert starts == sorted(starts) and [w["i"] for w in r["words"]] == list(range(len(starts)))
    assert [(t["term"], t["status"]) for t in r["terms"]] == [("Hello", "heard")]

    session.process(model, final=True)
    r = session.result()
    assert r["live"]["transcribed"] == r["duration"] == 9.0 and r["live"]["partial"] == ""
    assert 16 <= len(r["words"]) <= 19  # one word per 0.5 s, none lost or repeated at the cuts


def test_greedy_words_have_times():
    lp = frames_to_log_probs(spell("HI THERE"))
    assert [w["text"] for w in live.greedy_words(lp, VOCAB, FRAME_SECONDS)] == ["HI", "THERE"]


def test_live_endpoints():
    app = create_app(asr_loader=GrowingModel, translator=object(), corrector=llm.LLMCorrector(provider="none"))
    client = app.test_client()
    sid = client.post("/api/live", data={"glossary": "Hello", "mode": "apply"}).get_json()["live"]["id"]
    pcm = np.zeros(16000 * 4, "<i2").tobytes()
    for _ in range(2):
        res = client.post(f"/api/live/{sid}/audio", data=pcm, content_type="application/octet-stream")
        assert res.status_code == 200
    res = client.post(f"/api/live/{sid}/audio?final=1", data=pcm, content_type="application/octet-stream")
    data = res.get_json()
    assert data["duration"] == 12.0 and data["live"]["transcribed"] == 12.0 and data["words"]
    # the session ended with the final piece
    assert client.post(f"/api/live/{sid}/audio", data=pcm).status_code == 400
    assert client.post("/api/live", data={"mode": "loud"}).status_code == 400
    sid = client.post("/api/live", data={}).get_json()["live"]["id"]
    assert client.post(f"/api/live/{sid}/audio", data=b"abc").status_code == 400
    assert client.delete(f"/api/live/{sid}").get_json() == {"closed": True}


# ---------- LLM correction ----------
SEGS = [{"id": 0, "words": ["WE", "MET", "GOSHEN", "TODAY"],
         "flags": {2: {"risk": 0.9, "alts": ["GOSHAN"]}}}]


def test_parse_reply_keeps_only_flagged_words_and_labels_the_source():
    reply = ('Sure! {"fixes": [{"seg": 0, "i": 2, "new": "Gulshan", "source": "glossary"},'
             ' {"seg": 0, "i": 1, "new": "SAW", "source": "free"}, {"seg": 5, "i": 2, "new": "X"}]}')
    assert llm.parse_reply(reply, SEGS, ["Gulshan"]) == \
        [{"seg": 0, "i": 2, "old": "GOSHEN", "new": "GULSHAN", "source": "glossary"}]
    assert llm.parse_reply('{"fixes": [{"seg": 0, "i": 2, "new": "goshan"}]}', SEGS, [])[0]["source"] == "alt"
    assert llm.parse_reply('{"fixes": [{"seg": 0, "i": 2, "new": ""}]}', SEGS, [])[0]["source"] == "delete"
    assert llm.parse_reply('{"fixes": [{"seg": 0, "i": 2, "new": "Gosling"}]}', SEGS, [])[0]["source"] == "free"
    assert llm.parse_reply("no json here", SEGS, []) == []


def test_prompt_marks_flagged_words():
    prompt = llm.build_prompt(SEGS, ["Gulshan"])
    assert "Glossary: Gulshan" in prompt and "WE MET [2:GOSHEN] TODAY" in prompt
    assert "alternatives GOSHAN" in prompt


def test_corrector_is_off_without_a_key(monkeypatch):
    for key in ("LLM_PROVIDER", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "CLEARSCRIBE_APP_ENV_FILE"):
        monkeypatch.delenv(key, raising=False)
    c = llm.LLMCorrector()
    assert not c.enabled and c.describe() == "LLM correction: off" and c.correct(SEGS, []) == []


def test_corrector_falls_back_and_stops_at_the_rate_limit(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    c = llm.LLMCorrector(provider="openrouter", model="first", fallback="second")
    calls = []

    def fake(model, prompt):
        calls.append(model)
        if model == "first":
            raise RuntimeError("timeout")
        return '{"fixes": [{"seg": 0, "i": 2, "new": "GOSHAN"}]}'

    monkeypatch.setattr(c, "_openrouter", fake)
    assert c.correct([dict(s) for s in SEGS], []) == \
        [{"seg": 0, "i": 2, "old": "GOSHEN", "new": "GOSHAN", "source": "alt"}]
    assert calls == ["first", "second"] and "second" in c.status

    monkeypatch.setattr(c, "_openrouter", lambda m, p: (_ for _ in ()).throw(RuntimeError("rate limit: x")))
    assert c.complete("prompt") is None and c.limit_hit and c.complete("prompt") is None


def test_llm_endpoint_maps_fixes_to_transcript_words():
    class Corrector:
        enabled = True

        def describe(self):
            return "LLM correction: test"

        def correct(self, segs, glossary):
            assert [(s["words"], set(s["flags"])) for s in segs] == [(["MET", "GOSHEN"], {1}), (["TODAY"], set())]
            assert glossary == ["Gulshan"]
            return [{"seg": 0, "i": 1, "old": "GOSHEN", "new": "GULSHAN", "source": "glossary"}]

    client = create_app(asr_loader=GrowingModel, translator=object(), corrector=Corrector()).test_client()
    words = [{"text": "", "risk": 0.9}, {"text": "met", "risk": 0.1},
             {"text": "goshen", "risk": 0.8, "alternatives": [{"text": "goshan"}]},
             {"text": "today", "risk": 0.9, "locked": True}]
    res = client.post("/api/llm", json={"words": words, "glossary": ["Gulshan"], "threshold": 0.5,
                                        "segments": [{"first": 0, "last": 3}, {"first": 3, "last": 4}]})
    assert res.get_json()["fixes"] == [{"i": 2, "old": "goshen", "new": "gulshan", "source": "glossary"}]
    assert client.post("/api/llm", json={"words": "x", "segments": []}).status_code == 400
    assert client.post("/api/llm", json={"words": words, "segments": [{"first": 2, "last": 9}]}).status_code == 400
