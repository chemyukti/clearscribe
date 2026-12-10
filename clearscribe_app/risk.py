"""Word-error risk: the probability that a transcript word is wrong.

Uses the word-error detector of the Group 9 project (gradient-boosted trees trained on LibriSpeech dev
decodes of the same noise-robust model, AUROC 0.90), stored as plain arrays in
``assets/error_detector.npz`` (``tools/export_detector.py``) and evaluated with numpy. Its features are
the word's frame posteriors, its length and speaking rate, its position in the utterance and the
word's unigram probability in the LibriSpeech 3-gram language model (OpenSLR 11).

The unigram table is downloaded once by ``download_models.py``. Without it (or without the detector
file) the risk falls back to ``1 - confidence``, the app's earlier flagging rule.
"""

import gzip
import shutil
import threading
import urllib.request
from pathlib import Path

import numpy as np

from .config import DETECTOR_FILE, UNIGRAM_FILE

OOV_LOGP = -8.0         # unigram log10 probability of words the language model does not know
UTT_PAUSE_SECONDS = 0.6  # utterance features: split at pauses this long ...
UTT_MAX_SECONDS = 20.0   # ... or after this long (the detector was trained on single utterances)

# OpenSLR 11 and its mirrors, tried in order.
LM_URLS = [f"https://{host}/resources/11/3-gram.pruned.1e-7.arpa.gz"
           for host in ("www.openslr.org", "openslr.elda.org", "us.openslr.org", "openslr.trmal.net")]


class Detector:
    """The exported trees: P(wrong) = sigmoid(baseline + sum of one leaf value per tree)."""

    def __init__(self, path=DETECTOR_FILE):
        d = np.load(path, allow_pickle=False)
        self.features = [str(f) for f in d["features"]]
        self.baseline = float(d["baseline"])
        self.offsets = d["offsets"]
        self.feature, self.threshold = d["feature"].astype(np.int64), d["threshold"]
        self.missing_left, self.leaf = d["missing_left"], d["leaf"]
        self.left, self.right, self.value = d["left"].astype(np.int64), d["right"].astype(np.int64), d["value"]

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        rows = np.arange(len(x))
        raw = np.full(len(x), self.baseline)
        for off in self.offsets[:-1]:
            node = np.full(len(x), off)
            while True:
                inner = ~self.leaf[node]
                if not inner.any():
                    break
                v = x[rows, self.feature[node]]
                go_left = np.where(np.isnan(v), self.missing_left[node], v <= self.threshold[node])
                child = off + np.where(go_left, self.left[node], self.right[node])
                node = np.where(inner, child, node)
            raw += self.value[node]
        return 1.0 / (1.0 + np.exp(-raw))


_detector = None
_unigrams = None
_lock = threading.Lock()


def _load():
    """(detector, unigram table), or (None, None) when either is missing."""
    global _detector, _unigrams
    with _lock:
        if _detector is None:
            try:
                _detector = Detector()
                _unigrams = read_unigrams(UNIGRAM_FILE)
            except OSError:
                _detector, _unigrams = False, None
        return (_detector, _unigrams) if _detector else (None, None)


def available() -> bool:
    return _load()[0] is not None


def read_unigrams(path) -> dict:
    table = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            word, _, logp = line.rstrip("\n").partition("\t")
            if logp:
                table[word] = float(logp)
    return table


def unigrams_from_arpa(lines) -> dict:
    """log10 unigram probabilities from the lines of an ARPA file (stops at the bigrams)."""
    table, on = {}, False
    for line in lines:
        if line.startswith("\\1-grams"):
            on = True
            continue
        if not on:
            continue
        if line.startswith("\\2-grams") or line.startswith("\\end"):
            break
        parts = line.rstrip("\n").split("\t")
        if len(parts) >= 2 and parts[1].strip() not in ("<s>", "</s>", "<unk>"):
            table[parts[1].strip()] = float(parts[0])
    return table


def download_unigrams(dest=UNIGRAM_FILE, urls=LM_URLS) -> bool:
    """Fetch the unigram section of the LibriSpeech 3-gram LM (only the start of the file is read)."""
    dest = Path(dest)
    if dest.exists():
        return True
    for url in urls:
        try:
            with urllib.request.urlopen(url, timeout=60) as r, gzip.open(r, "rt", encoding="utf-8",
                                                                          errors="ignore") as f:
                table = unigrams_from_arpa(f)
        except (OSError, EOFError) as exc:  # no network, blocked host, or a cut-off download
            print(f"  {url}: {exc}")
            continue
        if table:
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".part")
            with open(tmp, "w", encoding="utf-8") as out:
                out.writelines(f"{w}\t{p}\n" for w, p in table.items())
            shutil.move(tmp, dest)
            return True
    return False


def word_posteriors(words, log_probs: np.ndarray, vocab, frame_seconds: float) -> list:
    """(conf_mean, conf_min) per word: the highest posterior at each of the word's frames where a
    letter (not a blank or word gap) wins, averaged and minimised, as in the detector's training data."""
    lp = log_probs.copy()
    if vocab.ignored_ids:
        lp[:, vocab.ignored_ids] = -1e4
    lp -= np.logaddexp.reduce(lp, axis=1, keepdims=True)
    out = []
    for w in words:
        s = int(round(w.start / frame_seconds))
        e = max(int(round(w.end / frame_seconds)), s + 1)
        seg = lp[s:e]
        if not len(seg):
            out.append((w.confidence, w.confidence))
            continue
        pmax, best = np.exp(seg.max(-1)), seg.argmax(-1)
        keep = (best != vocab.blank_id) & (best != vocab.delimiter_id)
        v = pmax[keep] if keep.any() else pmax
        out.append((float(v.mean()), float(v.min())))
    return out


def features(words, posteriors, unigrams: dict, names) -> np.ndarray:
    eps = 1e-4
    utt, start = [], None
    for i, w in enumerate(words):
        if i and (w.start - words[i - 1].end > UTT_PAUSE_SECONDS or w.end - start > UTT_MAX_SECONDS):
            start = None
        if start is None:
            start = w.start
            utt.append([])
        utt[-1].append(i)
    rows = []
    for ids in utt:
        means = [posteriors[i][0] for i in ids]
        u_mean, u_min = float(np.mean(means)), float(np.min(means))
        for pos, i in enumerate(ids):
            w, (c_mean, c_min) = words[i], posteriors[i]
            dur = max(w.end - w.start, 0.02)
            cm, cn = min(max(c_mean, eps), 1 - eps), min(max(c_min, eps), 1 - eps)
            f = {"conf_mean": c_mean, "conf_min": c_min,
                 "logit_mean": np.log(cm / (1 - cm)), "logit_min": np.log(cn / (1 - cn)),
                 "n_chars": len(w.text), "dur": dur, "chars_per_sec": len(w.text) / dur,
                 "unigram_logp": unigrams.get(w.text, OOV_LOGP),
                 "is_first": int(pos == 0), "is_last": int(pos == len(ids) - 1),
                 "utt_conf_mean": u_mean, "utt_conf_min": u_min, "utt_n_words": len(ids),
                 "rel_conf": c_mean - u_mean}
            rows.append([f[n] for n in names])
    return np.array(rows, dtype=np.float64)


def word_risk(words, log_probs: np.ndarray, vocab, frame_seconds: float) -> tuple:
    """(risk per word, "detector" or "confidence")."""
    detector, unigrams = _load()
    if detector is None or not words:
        return [round(1.0 - w.confidence, 4) for w in words], "confidence"
    post = word_posteriors(words, log_probs, vocab, frame_seconds)
    p = detector.predict(features(words, post, unigrams, detector.features))
    return [round(float(x), 4) for x in p], "detector"
