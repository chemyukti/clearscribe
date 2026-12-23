"""Examiner noise mixer: puts the project's own training / test noise into live or uploaded speech BEFORE the model.

Everything comes from group9_ds_ai_lab.data.noise (nothing is re-implemented):
  * noise sources   make_noise / the noise banks (white, pink, MUSAN noise + music = training; brown, ESC-50 = test only)
  * SNR mixing      mix_at_snr  (10*log10(P_speech / P_noise) = SNR, no clipping)
  * rooms           sample_rir + reverberate (simulated rooms = training, real measured rooms = test only)
  * phone channel   bandlimit   (16 kHz -> 8 kHz -> 16 kHz)
Order as in training (TrainAugmenter): reverb -> additive noise -> band-limit.

Upload: exactly the test-grid recipe on the whole file (seeded, exact SNR).
Live microphone (1-s chunks): the same steps made continuous -- one noise stream per recording (no restart clicks),
reverb by overlap-add (the room tail carries into the next chunk), a stateful phone filter, and the noise level set
from a running estimate of the SPEECH level (silent chunks would otherwise turn the noise off).
"""
from __future__ import annotations

import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt, sosfilt_zi

from . import noise as N

SR = 16000
ESC50_META = N.NOISE_DIR / "esc50_meta.csv"  # ESC-50 file name -> category (official ESC-50 metadata)

# value -> (label, kind, part, role)
NOISES = {
    "white": ("White noise", "white", "train", "training"),
    "pink": ("Pink noise", "pink", "train", "training"),
    "musan_noise": ("MUSAN noise (fans, traffic, machines…)", "musan_noise", "train", "training"),
    "musan_music": ("MUSAN music", "musan_music", "train", "training"),
    "brown": ("Brown noise (rumble)", "brown", "test", "test only"),
    "esc50": ("ESC-50 everyday sound", "esc50", "test", "test only"),
}
ROLE_ICON = {"training": "Training", "test only": "Test only"}
REVERBS = {"none": "No room", "train": "Simulated room (training)", "test": "Real measured room (test only)"}
BUF_S = 60  # live noise loop length (s)


def _bank_ok(name: str) -> bool:
    return (N.NOISE_DIR / f"{name}.npy").exists()


def available(kind: str) -> bool:
    if kind in N.SYNTHETIC:
        return True
    return _bank_ok(f"{kind}_train" if kind.startswith("musan") else "esc50_test")


def noise_choices():
    return [("None", "none")] + [(f"{ROLE_ICON[r]} · {lab}", v) for v, (lab, k, _, r) in NOISES.items() if available(k)]


def reverb_choices():
    out = [(REVERBS["none"], "none")]
    if _bank_ok("rir_sim_train"):
        out.append((REVERBS["train"], "train"))
    if _bank_ok("rir_real_test"):
        out.append((REVERBS["test"], "test"))
    return out


@lru_cache(1)
def esc50_categories() -> dict:
    """ESC-50 category -> indices into the esc50_test bank."""
    if not (ESC50_META.exists() and _bank_ok("esc50_test")):
        return {}
    cat = {r["filename"]: r["category"] for r in csv.DictReader(open(ESC50_META))}
    files = json.load(open(N.NOISE_DIR / "esc50_test.index.json"))["files"]
    out: dict = {}
    for k, f in enumerate(files):
        c = cat.get(Path(f).name)
        if c:
            out.setdefault(c, []).append(k)
    return dict(sorted(out.items()))


def esc50_choices():
    return [("Any (random mix of all 50)", "any")] + [(c.replace("_", " "), c) for c in esc50_categories()]


def _category_noise(cat: str, n: int, rng) -> tuple[np.ndarray, str]:
    """All clips of one ESC-50 category, shuffled and joined (more variety than one 5-s clip), tiled to n."""
    bank = N.get_bank("esc50_test")
    idx = list(esc50_categories()[cat])
    rng.shuffle(idx)
    parts = []
    for k in idx:
        s, L = int(bank.starts[k]), int(bank.lengths[k])
        parts.append(np.asarray(bank.audio[s: s + L], dtype=np.float32))
    x = np.concatenate(parts)
    return np.tile(x, int(np.ceil(n / len(x))))[:n], f"ESC-50 '{cat.replace('_', ' ')}' ({len(idx)} clips)"


def make_layer(kind: str, cat: str, n: int, rng) -> tuple[np.ndarray, str]:
    label, k, part, role = NOISES[kind]
    if k == "esc50" and cat and cat != "any" and cat in esc50_categories():
        x, desc = _category_noise(cat, n, rng)
    else:
        x, info = N.make_noise(k, n, rng, part=part)
        f = info.get("noise_file", "")
        desc = label + (f" ({Path(f).name})" if f and f not in N.SYNTHETIC else "")
    return x.astype(np.float32), f"{desc} [{role}]"


class Config(dict):
    """The UI settings: on, n1, cat1, snr1, n2, cat2, snr2, reverb, phone, seed."""

    @classmethod
    def from_ui(cls, on, n1, cat1, snr1, n2, cat2, snr2, reverb, phone, seed):
        return cls(on=bool(on), n1=n1 or "none", cat1=cat1, snr1=float(snr1), n2=n2 or "none", cat2=cat2,
                   snr2=float(snr2), reverb=reverb or "none", phone=bool(phone), seed=int(seed or 0))

    @property
    def active(self) -> bool:
        return self["on"] and (self["n1"] != "none" or self["n2"] != "none" or self["reverb"] != "none"
                               or self["phone"])

    def layers(self):
        return [(self[f"n{i}"], self[f"cat{i}"], self[f"snr{i}"]) for i in (1, 2) if self[f"n{i}"] != "none"]

    def describe(self) -> str:
        parts = []
        for kind, cat, snr in self.layers():
            lab = NOISES[kind][0] if not (kind == "esc50" and cat not in (None, "any")) else f"ESC-50 {cat.replace('_', ' ')}"
            parts.append(f"{lab} @ {snr:g} dB")
        if self["reverb"] != "none":
            parts.append("simulated room" if self["reverb"] == "train" else "real room")
        if self["phone"]:
            parts.append("phone band")
        return " + ".join(parts) or "clean"


def _norm_rir(rir: np.ndarray) -> np.ndarray:
    """As in noise.reverberate: aligned on the direct-path peak, unit energy."""
    peak = int(np.argmax(np.abs(rir)))
    r = rir[peak:].astype(np.float32)
    return r / (np.sqrt(np.sum(r.astype(np.float64) ** 2)) + 1e-9)


# ------------------------------------------------------------------------------------------ upload (exact)
def mix_file(clean: np.ndarray, cfg: Config) -> dict:
    """Whole-file mixing with the project functions, as on the test grid. Returns clean / noise / mix + info."""
    rng = np.random.default_rng(cfg["seed"])
    x = clean.astype(np.float32)
    notes = []
    if cfg["reverb"] != "none":
        x = N.reverberate(x, N.sample_rir(cfg["reverb"], rng))
    noise = np.zeros_like(x)
    for kind, cat, snr in cfg.layers():
        nz, desc = make_layer(kind, cat, len(x), rng)
        noise += N.mix_at_snr(x, nz, snr) - x  # the scaled noise exactly as mix_at_snr adds it
        notes.append(desc)
    mix = x + noise
    if cfg["phone"]:
        mix = N.bandlimit(mix)
    return {"clean": clean, "noise": noise, "mix": mix.astype(np.float32), "notes": notes,
            "snr": measured_snr(x, noise)}


def measured_snr(speech, noise):
    ps, pn = float(np.mean(np.square(speech, dtype=np.float64))), float(np.mean(np.square(noise, dtype=np.float64)))
    return None if pn < 1e-12 or ps < 1e-12 else 10 * np.log10(ps / pn)


# ------------------------------------------------------------------------------------------ live (streaming)
class LiveMixer:
    """Continuous version of the same pipeline for 1-s microphone chunks."""

    FRAME = 320  # 20 ms
    SPEECH_FLOOR = 10 ** (-50 / 10)  # frame power below -50 dBFS is silence

    def __init__(self, cfg: Config):
        self.cfg = cfg
        rng = np.random.default_rng(cfg["seed"])
        n = BUF_S * SR
        fade = SR // 10
        self.layers, self.notes = [], []
        for kind, cat, snr in cfg.layers():
            raw, desc = make_layer(kind, cat, n + fade, rng)
            buf = raw[:n].copy()
            ramp = np.linspace(0, 1, fade, dtype=np.float32)
            buf[:fade] = buf[:fade] * ramp + raw[n:n + fade] * (1 - ramp)  # seamless loop
            buf /= np.sqrt(np.mean(buf.astype(np.float64) ** 2)) + 1e-12  # unit power
            self.layers.append([buf, snr, 0])
            self.notes.append(desc)
        self.rir = _norm_rir(N.sample_rir(cfg["reverb"], rng)) if cfg["reverb"] != "none" else None
        self.tail = np.zeros(0, np.float32)
        self.sos = butter(10, 3800, fs=SR, output="sos") if cfg["phone"] else None
        self.zi = sosfilt_zi(self.sos) * 0 if cfg["phone"] else None
        self.p_speech = None
        self.clean, self.noise, self.mixed = [], [], []
        self.speech_pow, self.noise_pow = [], []

    def _speech_power(self, x):
        k = len(x) // self.FRAME
        if k == 0:
            return None
        p = np.mean(np.square(x[: k * self.FRAME].reshape(k, self.FRAME), dtype=np.float64), axis=1)
        act = p[(p > self.SPEECH_FLOOR) & (p > 0.05 * p.max())]
        return float(act.mean()) if len(act) >= 3 else None

    def process(self, x: np.ndarray) -> np.ndarray:
        x = x.astype(np.float32)
        n = len(x)
        self.clean.append(x)
        if self.rir is not None:
            y = fftconvolve(x, self.rir).astype(np.float32)
            m = min(len(self.tail), len(y))
            y[:m] += self.tail[:m]
            rest = self.tail[m:]
            out, tail = y[:n], y[n:]
            if len(rest):
                tail[: len(rest)] += rest
            self.tail = tail
            x = out
        ps = self._speech_power(x)
        if ps is not None:
            self.p_speech = ps if self.p_speech is None else 0.8 * self.p_speech + 0.2 * ps
            self.speech_pow.append(ps)
        level = self.p_speech if self.p_speech is not None else 1e-3  # until speech is heard: about -30 dBFS
        noise = np.zeros(n, np.float32)
        for lay in self.layers:
            buf, snr, pos = lay
            idx = (pos + np.arange(n)) % len(buf)
            noise += np.sqrt(level / 10 ** (snr / 10)) * buf[idx]
            lay[2] = (pos + n) % len(buf)
        if self.layers:
            self.noise_pow.append(float(np.mean(np.square(noise, dtype=np.float64))))
        self.noise.append(noise)
        mix = x + noise
        if self.sos is not None:
            mix, self.zi = sosfilt(self.sos, mix, zi=self.zi)
        mix = mix.astype(np.float32)
        self.mixed.append(mix)
        return mix

    def snr(self):
        if not self.speech_pow or not self.noise_pow:
            return None
        return 10 * np.log10(np.mean(self.speech_pow) / max(np.mean(self.noise_pow), 1e-12))

    def result(self, mix: np.ndarray | None = None) -> dict:
        """clean / noise / mix of the whole recording (mix defaults to the chunks returned by process())."""
        if mix is None:
            mix = np.concatenate(self.mixed) if self.mixed else np.zeros(0, np.float32)
        clean = np.concatenate(self.clean) if self.clean else np.zeros(0, np.float32)
        noise = np.concatenate(self.noise) if self.noise else np.zeros(0, np.float32)
        return {"clean": clean, "noise": noise, "mix": mix, "notes": self.notes, "snr": self.snr()}
