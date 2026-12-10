"""Live microphone transcription: the transcript grows while the speaker talks.

From the Group 9 app. The browser sends the recording in pieces (about one per second). The audio
not yet transcribed is decoded quickly (greedy) for a "listening…" preview, and cut into segments of
6-15 s at a pause between words, found from the model's own word timings (robust in noise) or, as a
fallback, from the loudness. Each finished segment goes through the full record-mode pipeline
(``review.transcribe``: glossary, error risk, replacement options), with 4 s of audio before and 1 s
after it as context; only the words whose centre lies inside the segment are kept.

A session lives in memory only, and is dropped when the recording stops or after a few idle minutes.
"""

import threading
import time
import uuid

import numpy as np

from clearscribe.config import SAMPLE_RATE

from .config import SEGMENT_MAX_WORDS, SEGMENT_PAUSE_SECONDS
from .review import term_status, transcribe

SR = SAMPLE_RATE
FRAME = 320                   # 20 ms
MIN_SEG_S, MAX_SEG_S = 6.0, 15.0
PAUSE_S = 0.3
CTX_L, CTX_R = 4.0, 1.0       # context decoded around each segment
IDLE_SECONDS = 15 * 60        # sessions untouched this long are dropped
MAX_SESSIONS = 16
MAX_SECONDS = 3 * 3600        # longest live recording


def greedy_words(log_probs: np.ndarray, vocab, frame_seconds: float) -> list:
    """Fast best-path decode: [{"text", "start", "end"}] (for the preview and the segment cuts)."""
    ids = log_probs.argmax(-1)
    words, chars, start, end, prev = [], [], None, None, None
    for t, i in enumerate(ids):
        i = int(i)
        if i == vocab.blank_id or i in vocab.ignored_ids:
            prev = i
            continue
        if i == vocab.delimiter_id:
            if chars:
                words.append({"text": "".join(chars), "start": start * frame_seconds,
                              "end": (end + 1) * frame_seconds})
            chars, start, prev = [], None, i
            continue
        if i != prev:
            chars.append(vocab.labels[i])
            start = t if start is None else start
        end, prev = t, i
    if chars:
        words.append({"text": "".join(chars), "start": start * frame_seconds, "end": (end + 1) * frame_seconds})
    return words


def sentence_ranges(words) -> list:
    ranges, start = [], 0
    for i in range(1, len(words) + 1):
        if i == len(words) or words[i]["start"] - words[i - 1]["end"] >= SEGMENT_PAUSE_SECONDS \
                or i - start >= SEGMENT_MAX_WORDS:
            ranges.append((start, i))
            start = i
    return ranges if words else []


class LiveSession:
    def __init__(self, terms, mode="apply", aggressive=False, boost=1.5):
        self.id = uuid.uuid4().hex
        self.terms, self.mode, self.aggressive, self.boost = terms, mode, aggressive, boost
        self.buf = np.zeros(SR * 60, np.float32)
        self.n = 0
        self.committed = 0
        self.view_s = 0.0
        self.partial = ""
        self.segments = 0
        self.words, self.matches, self.boosted = [], [], []
        self.timing = {"scoring_seconds": 0.0, "decoding_seconds": 0.0, "review_seconds": 0.0}
        self.risk_model = None
        self.flag_threshold = None
        self.lock = threading.Lock()
        self.touched = time.monotonic()

    # ---------- audio ----------
    def add(self, x: np.ndarray):
        n = self.n + len(x)
        if n > MAX_SECONDS * SR:
            raise ValueError("The live recording is too long; stop and start a new one.")
        if n > len(self.buf):
            nb = np.zeros(max(n, 2 * len(self.buf)), np.float32)
            nb[:self.n] = self.buf[:self.n]
            self.buf = nb
        self.buf[self.n:n] = x
        self.n = n

    @property
    def duration(self):
        return self.n / SR

    # ---------- segmentation ----------
    def _energy_cut(self):
        """Middle of the first pause (>= 0.3 s of low energy) after 6 s, else the quietest point of the
        last 5 s once 15 s are pending."""
        c, n = self.committed, self.n
        x = self.buf[c:n]
        nf = len(x) // FRAME
        if nf < 2:
            return None
        e = 10 * np.log10(np.mean(x[:nf * FRAME].reshape(nf, FRAME).astype(np.float64) ** 2, axis=1) + 1e-10)
        lo, hi = np.percentile(e, 10), np.percentile(e, 90)
        quiet = e < lo + 0.3 * (hi - lo)
        need = int(PAUSE_S / 0.02)
        f = 0
        while f < nf:
            if not quiet[f]:
                f += 1
                continue
            g = f
            while g + 1 < nf and quiet[g + 1]:
                g += 1
            mid = (f + g) // 2
            if g - f + 1 >= need and mid * 0.02 >= MIN_SEG_S:
                return c + mid * FRAME
            f = g + 1
        if n - c >= MAX_SEG_S * SR:
            a, b = int((MAX_SEG_S - 5) / 0.02), int(MAX_SEG_S / 0.02)
            k = a + int(np.argmin(np.convolve(e[a:b], np.ones(5) / 5, mode="same")))
            return c + k * FRAME
        return None

    def _cut(self, words):
        """Between two words: the first gap >= 0.25 s after 6 s that is not at the growing end; once
        15 s are pending, the widest gap (or the loudness-based fallback)."""
        c = self.committed
        pend = min((self.n - c) / SR, self.view_s)
        if pend < MIN_SEG_S:
            return None
        gaps = [(words[i + 1]["start"] - words[i]["end"], (words[i]["end"] + words[i + 1]["start"]) / 2)
                for i in range(len(words) - 1)]
        for g, mid in gaps:
            if g >= 0.25 and MIN_SEG_S <= mid <= pend - max(0.8, CTX_R):
                return c + int(mid * SR)
        if words and pend - words[-1]["end"] >= 0.8 and words[-1]["end"] >= MIN_SEG_S:
            return c + int((words[-1]["end"] + 0.3) * SR)
        if pend >= MAX_SEG_S:
            inside = [(g, mid) for g, mid in gaps if 2.0 <= mid <= MAX_SEG_S]
            if inside:
                return c + int(max(inside)[1] * SR)
            return c + int(MAX_SEG_S * SR) if not words else self._energy_cut()
        return None

    def _preview(self, model):
        c = self.committed
        if self.n - c < 0.4 * SR:
            self.partial, self.view_s = "", (self.n - c) / SR
            return []
        e = min(self.n, c + int((MAX_SEG_S + 3) * SR))
        scores = model.score(self.buf[c:e].copy())
        words = greedy_words(scores.log_probs, scores.vocab, scores.frame_seconds)
        self.partial = " ".join(w["text"] for w in words).lower()
        self.view_s = (e - c) / SR
        return words

    # ---------- transcription ----------
    def _commit(self, model, cut):
        c = self.committed
        self.committed = cut
        if cut - c < 0.25 * SR:
            return
        a, b = max(c - int(CTX_L * SR), 0), min(cut + int(CTX_R * SR), self.n)
        r = transcribe(self.buf[a:b].copy(), self.terms, model, self.boost, self.mode, self.aggressive)
        off, lo, hi = a / SR, (c - a) / SR, (cut - a) / SR
        own = [k for k, w in enumerate(r["words"]) if lo <= (w["start"] + w["end"]) / 2 < hi]
        k0, k1 = (own[0], own[-1] + 1) if own else (0, 0)
        shift = len(self.words) - k0
        seg = self.segments
        self.segments += 1
        for w in r["words"][k0:k1]:
            self.words.append({**w, "i": w["i"] + shift, "start": round(w["start"] + off, 3),
                               "end": round(w["end"] + off, 3)})
        for m in r["glossary_matches"]:
            inside = k0 <= m["a_start"] and m["a_end"] <= k1 and (m["a_end"] > m["a_start"] or
                                                                   lo <= (m["start"] + m["end"]) / 2 < hi)
            if not inside or not own:
                continue
            m = {**m, "id": f"s{seg}{m['id']}", "a_start": m["a_start"] + shift, "a_end": m["a_end"] + shift}
            for k in ("start", "end", "replay_start", "replay_end"):
                m[k] = round(m[k] + off, 3)
            if "group" in m:
                m["group"] = f"s{seg}{m['group']}"
            self.matches.append(m)
        self.boosted += [{**w, "start": round(w["start"] + off, 3), "end": round(w["end"] + off, 3)}
                         for w in r["boosted"] if lo <= (w["start"] + w["end"]) / 2 < hi]
        for k in self.timing:
            self.timing[k] += r["timing"][k]
        self.risk_model, self.flag_threshold = r["risk_model"], r["flag_threshold"]

    def process(self, model, final=False, max_segments=1) -> int:
        """Transcribe up to ``max_segments`` finished segments; all of the rest when ``final``."""
        self.touched = time.monotonic()
        k = 0
        if final:
            if self.n > self.committed:
                self._commit(model, self.n)
                k = 1
            self.partial = ""
            return k
        while k < max_segments:
            cut = self._cut(self._preview(model))
            if cut is None:
                break
            self._commit(model, cut)
            k += 1
        if k:
            self._preview(model)
        return k

    def result(self) -> dict:
        segments = [{"start": self.words[a]["start"], "end": self.words[b - 1]["end"], "first": a, "last": b}
                    for a, b in sentence_ranges(self.words)]
        t = sum(self.timing.values())
        return {
            "duration": round(self.duration, 3),
            "glossary": [x.display for x in self.terms],
            "words": self.words,
            "segments": segments,
            "glossary_matches": self.matches,
            "terms": term_status(self.terms, [w["text"].upper() for w in self.words], self.matches),
            "boosted": self.boosted,
            "mode": self.mode,
            "aggressive": self.aggressive,
            "risk_model": self.risk_model,
            "flag_threshold": self.flag_threshold,
            "timing": {**{k: round(v, 3) for k, v in self.timing.items()},
                       "real_time_factor": round(t / (self.committed / SR), 3) if self.committed else None},
            "live": {"id": self.id, "partial": self.partial, "segments": self.segments,
                     "transcribed": round(self.committed / SR, 3)},
        }


class LiveSessions:
    """The open live sessions of this server process."""

    def __init__(self):
        self._sessions = {}
        self._lock = threading.Lock()

    def open(self, session: LiveSession) -> LiveSession:
        with self._lock:
            now = time.monotonic()
            for sid in [s for s, x in self._sessions.items() if now - x.touched > IDLE_SECONDS]:
                del self._sessions[sid]
            if len(self._sessions) >= MAX_SESSIONS:
                raise RuntimeError("Too many live recordings are open on this server; try again shortly.")
            self._sessions[session.id] = session
        return session

    def get(self, sid):
        with self._lock:
            return self._sessions.get(sid)

    def close(self, sid):
        with self._lock:
            return self._sessions.pop(sid, None)
