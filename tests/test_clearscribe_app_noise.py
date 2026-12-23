"""Added noise: the Group 9 training / test noise mixed into uploads and live recordings (handover acceptance checks)."""

import io
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from clearscribe.audio import load_audio
from clearscribe_app import llm
from clearscribe_app import noise as nz
from clearscribe_app.app import create_app
from clearscribe_app.g9noise import noise_mix
from test_clearscribe_app_features import GrowingModel

EXAMPLE = Path(__file__).resolve().parents[1] / "clearscribe_app" / "static" / "examples" / "librispeech_clean.flac"
COMBINED = {"noise1": "esc50", "esc1": "dog", "snr1": 0, "noise2": "musan_music", "snr2": 10,
            "room": "test", "phone": True, "seed": 0}
# MUSAN, ESC-50 and the rooms come from g9noise/noise_pack/ (or G9_NOISE_DIR); the synthetic noises need nothing.
needs_pack = pytest.mark.skipif(not (noise_mix.available("esc50") and noise_mix.available("musan_music")
                                     and noise_mix._bank_ok("rir_real_test")), reason="noise banks not installed")


@pytest.fixture(scope="module")
def speech():
    return load_audio(str(EXAMPLE))


@pytest.fixture
def client():
    app = create_app(asr_loader=GrowingModel, translator=object(), corrector=llm.LLMCorrector(provider="none"))
    return app.test_client()


def flac(wave):
    buf = io.BytesIO()
    sf.write(buf, wave, 16000, format="FLAC")
    buf.seek(0)
    return buf


def test_settings_that_add_nothing_are_no_noise():
    assert nz.config(None) is None and nz.config("") is None
    assert nz.config({"on": False, "noise1": "white"}) is None
    assert nz.config({"noise1": "none"}) is None
    assert nz.config(json.dumps({"noise1": "white", "snr1": 5})).describe() == "White noise @ 5 dB"
    for bad in ({"noise1": "jet engine"}, {"room": "cave"}, {"noise1": "white", "snr1": 99}, "{not json"):
        with pytest.raises(nz.NoiseError):
            nz.config(bad)


@needs_pack
def test_upload_snr_is_exact(speech):
    assert nz.mix_file(speech, nz.config({"noise1": "white", "snr1": 5}))["snr"] == pytest.approx(5.0, abs=0.005)
    r = nz.mix_file(speech, nz.config(COMBINED))
    assert r["snr"] == pytest.approx(-0.43, abs=0.005)      # the handover's reference value
    assert len(r["mix"]) == len(r["clean"]) == len(r["noise"]) == len(speech)


def test_live_noise_is_continuous_and_near_the_target(speech):
    ln = nz.LiveNoise()
    ln.set(nz.config({"noise1": "pink", "snr1": 5}))
    for i in range(0, len(speech), 16000):
        ln.process(speech[i:i + 16000])
    r = ln.result()
    assert abs(r["snr"] - 5) < 2
    jumps = np.abs(np.diff(r["noise"]))
    assert jumps[15999::16000].max() <= np.percentile(jumps, 99.99)   # no click where the 1-s chunks meet


def test_live_noise_can_change_while_recording(speech):
    ln = nz.LiveNoise()
    ln.set(None)
    for k, i in enumerate(range(0, 20 * 16000, 16000)):
        if k == 5:
            ln.set(nz.config({"noise1": "white", "snr1": 10}))
        if k == 15:
            ln.set(None)
        ln.process(speech[i:i + 16000])
    r = ln.result()
    assert ln.used and [(p["start"], p["condition"]) for p in r["parts"]] == [
        (0.0, "no noise"), (5.0, "White noise @ 10 dB"), (15.0, "no noise")]
    assert np.allclose(r["clean"], speech[:20 * 16000]) and len(r["mix"]) == 20 * 16000


@needs_pack
def test_options(client):
    o = client.get("/api/noise/options").get_json()
    assert {n["value"] for n in o["noises"]} >= {"none", "white", "pink", "brown", "esc50", "musan_noise", "musan_music"}
    assert {r["value"] for r in o["rooms"]} == {"none", "train", "test"}
    assert "dog" in {c["value"] for c in o["esc50"]} and len(o["presets"]) == 6


def test_upload_without_noise_is_unchanged(client, speech):
    plain = client.post("/api/transcribe", data={"audio": (flac(speech), "a.flac")}).get_json()
    off = client.post("/api/transcribe", data={"audio": (flac(speech), "a.flac"),
                                               "noise": json.dumps({"on": False, "noise1": "white"})}).get_json()
    assert "heard" not in plain and "heard" not in off
    assert [w["text"] for w in off["words"]] == [w["text"] for w in plain["words"]]


@needs_pack
def test_upload_with_noise_returns_what_the_model_heard(client, speech):
    res = client.post("/api/transcribe", data={"audio": (flac(speech), "a.flac"), "noise": json.dumps(COMBINED)})
    h = res.get_json()["heard"]
    assert h["snr_db"] == pytest.approx(-0.43, abs=0.01)
    assert h["condition"] == "ESC-50 dog @ 0 dB + MUSAN music @ 10 dB + real room + phone band"
    for kind, url in h["audio"].items():
        wav = client.get(url)
        assert wav.status_code == 200 and wav.mimetype == "audio/wav"
        assert len(sf.read(io.BytesIO(wav.data))[0]) == len(speech)
    cmp = client.post(f"/api/heard/{h['id']}/compare").get_json()
    assert {"clean", "noisy", "ops", "changed", "changed_pct"} <= set(cmp)
    assert client.get(f"/api/heard/{h['id']}/other.wav").status_code == 404
    assert client.get("/api/heard/nope/mix.wav").status_code == 404
    bad = client.post("/api/transcribe", data={"audio": (flac(speech), "a.flac"), "noise": '{"noise1": "x"}'})
    assert bad.status_code == 400


def test_live_with_noise(client):
    sid = client.post("/api/live", data={"noise": json.dumps({"noise1": "pink", "snr1": 5})}).get_json()["live"]["id"]
    tone = (0.1 * np.sin(np.arange(16000 * 2) / 5) * 32767).astype("<i2").tobytes()
    assert client.post(f"/api/live/{sid}/audio", data=tone).status_code == 200
    assert client.post(f"/api/live/{sid}/noise", json={"noise": {"noise1": "white", "snr1": 10}}).get_json() == {
        "condition": "White noise @ 10 dB"}
    data = client.post(f"/api/live/{sid}/audio?final=1", data=tone).get_json()
    h = data["heard"]
    assert [p["condition"] for p in h["parts"]] == ["Pink noise @ 5 dB", "White noise @ 10 dB"]
    assert h["parts"][1]["start"] == 2.0 and h["duration"] == 4.0
    # without noise there is nothing to show
    sid = client.post("/api/live", data={}).get_json()["live"]["id"]
    assert "heard" not in client.post(f"/api/live/{sid}/audio?final=1", data=tone).get_json()


def test_audio_demo_is_served_from_the_assets_folder(tmp_path, monkeypatch, client):
    (tmp_path / "audio_demo").mkdir()
    (tmp_path / "audio_demo" / "index.html").write_text("<h1>demo</h1>")
    monkeypatch.setattr(nz, "LOCAL_DEMO", tmp_path / "missing")
    monkeypatch.setattr(nz, "assets_dir", lambda download=False: tmp_path)
    assert b"/audio-demo/" in client.get("/").data
    (tmp_path / "audio_demo" / "clips.js").write_text("var CLIPS = [];")
    page = client.get("/audio-demo/")
    assert page.status_code == 200 and b"How noise is mixed into speech" in page.data   # the restyled page
    assert b"data-theme-button" in page.data and b"/noise-lab" in page.data
    assert client.get("/audio-demo/clips.js").data == b"var CLIPS = [];"              # data from the assets
    assert client.get("/audio-demo/nothing.js").status_code == 404
    monkeypatch.setattr(nz, "assets_dir", lambda download=False: None)
    assert b"/audio-demo/" not in client.get("/").data and client.get("/audio-demo/").status_code == 404


# ---------- Noise Lab ----------
def mix(client, wave, settings):
    return client.post("/api/noise/mix", data={"audio": (flac(wave), "speech.flac"), "noise": json.dumps(settings)})


def test_noise_lab_page(client):
    page = client.get("/noise-lab")
    assert page.status_code == 200 and b"Noise Lab" in page.data and b"Transcribe this mix" in page.data
    assert b"/noise-lab" in client.get("/").data   # linked from the main page


def test_noise_lab_mix_white_5_db(client, speech):
    res = mix(client, speech, {"noise1": "white", "snr1": 5})
    h = res.get_json()["heard"]
    assert res.status_code == 200 and h["snr_db"] == pytest.approx(5.0, abs=0.1)
    assert h["condition"] == "White noise @ 5 dB" and "words" not in res.get_json()   # mixed, not transcribed
    info = client.get(f"/api/heard/{h['id']}/info").get_json()
    assert info["condition"] == h["condition"] and info["audio"]["mix"] == h["audio"]["mix"]
    assert client.get(f"/api/heard/{h['id']}/mix.wav").status_code == 200
    assert client.get("/api/heard/0123456789abcdef/info").get_json() == {"expired": True}


@needs_pack
def test_noise_lab_mix_dog_preset(client, speech):
    h = mix(client, speech, nz.PRESETS["Dog barking"]).get_json()["heard"]
    assert h["snr_db"] == pytest.approx(5.0, abs=0.1) and h["condition"] == "ESC-50 dog @ 5 dB"


def test_noise_lab_mix_errors(client, speech):
    for bad in ({"noise1": "jet engine"}, {"noise1": "white", "snr1": 99}, {"room": "cave"}):
        res = mix(client, speech[:16000], bad)
        assert res.status_code == 400 and res.get_json()["error"]
    assert mix(client, speech[:16000], {"noise1": "none"}).status_code == 400          # nothing to mix
    assert client.post("/api/noise/mix", data={"noise": '{"noise1": "white"}'}).status_code == 400   # no audio
    long = np.tile(speech, 2)   # 68 s
    res = mix(client, long, {"noise1": "white", "snr1": 5})
    assert res.status_code == 400 and "60 s" in res.get_json()["error"]
