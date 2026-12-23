"""Noise mixing for ClearScribe: the Group 9 project's own training / test noise (g9noise), put into an uploaded
or live recording before the model hears it, and the store behind the "What the model heard" players.

Off (no "noise" field, or nothing selected) leaves ClearScribe exactly as it was.
"""

from __future__ import annotations

import difflib
import io
import json
import os
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf

from .g9noise import noise as G9N
from .g9noise import noise_mix as NM

SR = 16000
# The noise banks (noise_pack/) and the audio demo (audio_demo/) are kept in a Hugging Face dataset; a local copy in
# g9noise/noise_pack or static/audio_demo, or G9_NOISE_DIR, is used first. G9_ASSETS_REPO="" turns the download off.
ASSETS_REPO = os.environ.get("G9_ASSETS_REPO", "ChemYukti/g9-assets")
HERE = Path(__file__).resolve().parent
LOCAL_DEMO = HERE / "static" / "audio_demo"
HEARD_TTL_S = 30 * 60   # recordings kept for the players
HEARD_MAX = 8           # at most this many recordings, stored as float16 (3 copies: clean, noise, mix)

PRESETS = {
    "Café music": {"noise1": "musan_music", "snr1": 10},
    "Dog barking": {"noise1": "esc50", "esc1": "dog", "snr1": 5},
    "Rain in a real room": {"noise1": "esc50", "esc1": "rain", "snr1": 5, "room": "test"},
    "Phone call in traffic": {"noise1": "musan_noise", "snr1": 10, "phone": True},
    "Crying baby + music": {"noise1": "esc50", "esc1": "crying_baby", "snr1": 5, "noise2": "musan_music", "snr2": 15},
    "Extreme: white noise 0 dB": {"noise1": "white", "snr1": 0},
}


class NoiseError(ValueError):
    pass


def assets_dir(download: bool = False) -> Path | None:
    """The dataset's folder in the Hugging Face cache (downloaded first with download=True), or None."""
    if not ASSETS_REPO:
        return None
    try:
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(ASSETS_REPO, repo_type="dataset", local_files_only=not download))
    except Exception:  # not downloaded yet, no network, or no access
        return None


def use_assets(root: Path | None):
    """Read the noise banks from the dataset, unless G9_NOISE_DIR or a local noise_pack/ is there."""
    pack = root / "noise_pack" if root else None
    if pack and pack.is_dir() and "G9_NOISE_DIR" not in os.environ and not (HERE / "g9noise" / "noise_pack").is_dir():
        G9N.NOISE_DIR = pack
        NM.ESC50_META = pack / "esc50_meta.csv"
        NM.esc50_categories.cache_clear()


def audio_demo_dir() -> Path | None:
    for d in (LOCAL_DEMO, (assets_dir() or Path("/nonexistent")) / "audio_demo"):
        if (d / "index.html").is_file():
            return d
    return None


use_assets(assets_dir())  # from the cache only: starting the app never waits for the network


def options() -> dict:
    """Choices for the "Add noise" panel."""
    def lab(pairs):
        return [{"label": a, "value": b} for a, b in pairs]
    roles = {v: r for v, (_, _, _, r) in NM.NOISES.items()}
    noises = [{**n, "role": roles.get(n["value"])} for n in lab(NM.noise_choices())]
    return {"noises": noises, "rooms": lab(NM.reverb_choices()), "esc50": lab(NM.esc50_choices()),
            "presets": PRESETS, "snr_min": -5, "snr_max": 20}


def config(raw) -> NM.Config | None:
    """The optional "noise" field (JSON string or dict) -> mixer config, or None when nothing is mixed in."""
    if not raw:
        return None
    try:
        s = json.loads(raw) if isinstance(raw, str) else dict(raw)
        cfg = NM.Config.from_ui(s.get("on", True), s.get("noise1", "none"), s.get("esc1", "any"), s.get("snr1", 10),
                                s.get("noise2", "none"), s.get("esc2", "any"), s.get("snr2", 15),
                                s.get("room", "none"), s.get("phone", False), s.get("seed", 0))
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise NoiseError(f"Bad noise settings ({exc}).")
    valid = {v for _, v in NM.noise_choices()}
    rooms = {v for _, v in NM.reverb_choices()}
    cats = {v for _, v in NM.esc50_choices()}
    for i in (1, 2):
        if cfg[f"n{i}"] not in valid:
            raise NoiseError(f"Unknown noise {cfg[f'n{i}']!r}.")
        if cfg[f"cat{i}"] not in cats:
            cfg[f"cat{i}"] = "any"
        if not -10 <= cfg[f"snr{i}"] <= 40:
            raise NoiseError("SNR must be between -10 and 40 dB.")
    if cfg["reverb"] not in rooms:
        raise NoiseError(f"Unknown room {cfg['reverb']!r}.")
    return cfg if cfg.active else None


def mix_file(wave: np.ndarray, cfg: NM.Config) -> dict:
    """Upload: the whole file mixed exactly as on the Group 9 test grid (seeded, exact SNR)."""
    r = NM.mix_file(wave.astype(np.float32), cfg)
    r["parts"] = [{"start": 0.0, "condition": cfg.describe(), "notes": r["notes"]}]
    return r


class LiveNoise:
    """Live recording: the Group 9 LiveMixer (continuous noise, room tail, phone filter, speech-level SNR).
    The settings may change while recording (by hand, or the automatic mode every few seconds); each change starts
    a new part, and the players and the SNR cover the whole recording."""

    def __init__(self):
        self.parts = []      # {"start", "cfg", "mixer", "clean", "mixed"} (clean / mixed: chunks without a mixer)
        self.t = 0.0

    def set(self, cfg: NM.Config | None):
        cur = self.parts[-1]["cfg"] if self.parts else None
        if cfg == cur and self.parts:
            return
        self.parts.append({"start": round(self.t, 2), "cfg": cfg, "mixer": NM.LiveMixer(cfg) if cfg else None,
                           "clean": []})

    @property
    def used(self) -> bool:
        return any(p["mixer"] is not None for p in self.parts)

    def process(self, x: np.ndarray) -> np.ndarray:
        self.t += len(x) / SR
        if not self.parts:
            self.set(None)
        part = self.parts[-1]
        if part["mixer"] is None:
            part["clean"].append(x.astype(np.float32))
            return x
        return part["mixer"].process(x)

    def result(self) -> dict:
        clean, noise, mix, notes, parts = [], [], [], [], []
        sp, npow = [], []
        for p in self.parts:
            if p["mixer"] is None:
                c = np.concatenate(p["clean"]) if p["clean"] else np.zeros(0, np.float32)
                clean.append(c), noise.append(np.zeros_like(c)), mix.append(c)
                parts.append({"start": p["start"], "condition": "no noise", "notes": []})
                continue
            m = p["mixer"]
            r = m.result()
            clean.append(r["clean"]), noise.append(r["noise"]), mix.append(r["mix"])
            notes += [n for n in r["notes"] if n not in notes]
            sp += m.speech_pow
            npow += m.noise_pow
            parts.append({"start": p["start"], "condition": p["cfg"].describe(), "notes": r["notes"]})
        cat = lambda xs: np.concatenate(xs) if xs else np.zeros(0, np.float32)  # noqa: E731
        snr = 10 * np.log10(np.mean(sp) / max(np.mean(npow), 1e-12)) if sp and npow else None
        return {"clean": cat(clean), "noise": cat(noise), "mix": cat(mix), "notes": notes, "snr": snr,
                "parts": parts}


def wav_bytes(x: np.ndarray) -> io.BytesIO:
    buf = io.BytesIO()
    sf.write(buf, np.clip(np.asarray(x, np.float32), -1, 1), SR, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return buf


class HeardStore:
    """clean / noise / mix of recent noisy recordings, for the players and the clean-vs-noisy comparison."""

    def __init__(self):
        self._items: dict = {}
        self._lock = threading.Lock()

    def put(self, heard: dict) -> dict:
        hid = uuid.uuid4().hex[:16]
        now = time.monotonic()
        with self._lock:
            for k in [k for k, v in self._items.items() if now - v["time"] > HEARD_TTL_S]:
                del self._items[k]
            while len(self._items) >= HEARD_MAX:
                del self._items[min(self._items, key=lambda k: self._items[k]["time"])]
            self._items[hid] = {**heard, "time": now,
                                **{k: np.asarray(heard[k], np.float16) for k in ("clean", "noise", "mix")}}
        parts = heard["parts"]
        summary = {"id": hid, "condition": " → ".join(p["condition"] for p in parts) if len(parts) > 1
                   else parts[0]["condition"],
                   "parts": parts, "notes": heard["notes"],
                   "snr_db": None if heard["snr"] is None else round(float(heard["snr"]), 2),
                   "duration": round(len(heard["mix"]) / SR, 2),
                   "audio": {k: f"/api/heard/{hid}/{k}.wav" for k in ("clean", "noise", "mix")}}
        with self._lock:
            if hid in self._items:
                self._items[hid]["summary"] = summary
        return summary

    def get(self, hid):
        with self._lock:
            item = self._items.get(hid)
            if item is not None:
                item["time"] = time.monotonic()
            return item


def word_diff(clean_text: str, noisy_text: str) -> dict:
    """Word-level diff of the clean and the noisy transcript, and the share of clean words the noise changed."""
    a, b = clean_text.split(), noisy_text.split()
    ops, changed = [], 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        ops.append({"op": tag, "clean": " ".join(a[i1:i2]), "noisy": " ".join(b[j1:j2])})
        if tag != "equal":
            changed += max(i2 - i1, j2 - j1)
    return {"ops": ops, "changed": changed, "words": len(a),
            "changed_pct": round(100 * changed / max(1, len(a)), 1)}
