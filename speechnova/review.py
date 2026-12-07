"""Record mode: transcript with prediction-based glossary words and replacement options.

Glossary words (up to 20) are integrated into the transcript through the model's prediction:

1. Candidate places: every stretch of the standard transcript (1 to n+2 words for an n-word term)
   whose spelling looks like the term, plus every place where the glossary-boosted beam search
   (ClearScribe's decoder) wrote the term.
2. Prediction: each candidate is scored by how well the audio supports the term there, compared with
   the words that were heard: the best CTC path for each over the same frames, as an average
   per-character agreement, ``exp(-max(0, heard - term) / characters)``. 100 % means the model finds
   the term at least as likely as what it heard.
3. Candidates with a prediction of at least ``GLOSSARY_INTEGRATE`` whose heard words also look like
   the term are written into the transcript; others with at least ``GLOSSARY_SUGGEST`` wait for
   review. Each can be replayed, and reverted or accepted.

Every low-confidence word is also flagged, with replacement options scored the same way: other
spellings the frame posteriors nearly support (the runner-up character at the least certain frames)
and look-alike glossary words. The user can also type a replacement.
"""

import time
from difflib import SequenceMatcher

import numpy as np

from clearscribe.config import SAMPLE_RATE
from clearscribe.decoder import beam_decode
from clearscribe.glossary import build_suggestions, find_occurrences

from .align import align_words, path_score
from .config import (GLOSSARY_INTEGRATE, GLOSSARY_SUGGEST, LOW_CONFIDENCE, MAX_ALTERNATIVES,
                     MIN_ALTERNATIVE, REPLAY_PADDING_SECONDS, SEGMENT_MAX_WORDS,
                     SEGMENT_PAUSE_SECONDS)
from .speech import tidy

PAD_FRAMES = 2          # frames of context around a word when scoring replacement options
UNCERTAIN_FRAMES = 6    # how many of the least certain frames to try the runner-up character at
MIN_RUNNER_UP = 0.02    # runner-up characters less likely than this are not tried
GLOSSARY_LOOKALIKE = 0.4    # spelling similarity a stretch needs before it is scored
MAX_EXTRA_WORDS = 2         # a term may replace up to this many more words than it has
EXTRA_WORD_PENALTY = 0.05   # ranking penalty per word beyond the term's own length
INTEGRATE_SIMILARITY = 0.5  # spelling similarity needed to write a term in without review


def _labels(text, vocab):
    char_id = {lab: i for i, lab in enumerate(vocab.labels)}
    out = []
    for ch in text.replace(" ", vocab.labels[vocab.delimiter_id]):
        if ch not in char_id:
            return None
        out.append(char_id[ch])
    return out


def _collapse(ids, vocab) -> str:
    out, prev = [], None
    for i in ids:
        if i != prev and i != vocab.blank_id and i not in vocab.ignored_ids:
            out.append(" " if i == vocab.delimiter_id else vocab.labels[i])
        prev = i
    return " ".join("".join(out).split())


def _model_variants(span: np.ndarray, vocab) -> set:
    """Spellings obtained by swapping in the runner-up symbol at the least certain frames."""
    order = np.argsort(-span, axis=1)
    best, second = order[:, 0], order[:, 1]
    p = np.exp(span)
    rows = np.arange(len(span))
    margin = p[rows, best] - p[rows, second]
    candidates = [t for t in np.argsort(margin) if p[t, second[t]] >= MIN_RUNNER_UP][:UNCERTAIN_FRAMES]
    variants = set()
    for t in candidates:
        ids = best.copy()
        ids[t] = second[t]
        variants.add(_collapse(ids, vocab))
        # the runner-up may also be held for the neighbouring frame (a longer sound)
        for u in (t - 1, t + 1):
            if 0 <= u < len(ids) and second[u] == second[t]:
                ids2 = ids.copy()
                ids2[u] = second[t]
                variants.add(_collapse(ids2, vocab))
    return {v for v in variants if v}


def _frames(start, end, frame_seconds, total, pad=PAD_FRAMES):
    return (max(0, int(round(start / frame_seconds)) - pad),
            min(total, int(round(end / frame_seconds)) + pad))


def _text_score(span, text, vocab):
    """Best CTC path score for ``text`` over ``span`` (an empty text is all blanks)."""
    if not text.strip():
        return float(span[:, vocab.blank_id].sum())
    labels = _labels(text, vocab)
    return path_score(span, labels, vocab.blank_id) if labels else None


def prediction(span, candidate: str, heard: str, vocab):
    """Per-frame agreement of the audio with ``candidate`` versus ``heard`` (0..1)."""
    cand = _text_score(span, candidate, vocab)
    base = _text_score(span, heard, vocab)
    if cand is None or base is None:
        return None
    return float(np.exp(-max(0.0, base - cand) / max(1, len(span))))


def _similar(a: str, b: str) -> float:
    return SequenceMatcher(a=a.replace(" ", ""), b=b.replace(" ", ""), autojunk=False).ratio()


def alternatives(word, log_probs: np.ndarray, vocab, frame_seconds: float, terms=(),
                 limit: int = MAX_ALTERNATIVES) -> list:
    """Replacement options for one flagged word, best predicted first."""
    a, b = _frames(word.start, word.end, frame_seconds, len(log_probs))
    span = log_probs[a:b]
    if len(span) == 0:
        return []
    options = {}
    c0, c1 = _frames(word.start, word.end, frame_seconds, len(log_probs), pad=0)
    for text in _model_variants(log_probs[c0:c1] if c1 > c0 else span, vocab):
        if text != word.text:
            options[text] = ("model", text.lower())
    for term in terms:
        if term.normalized != word.text and _similar(term.normalized, word.text) >= GLOSSARY_LOOKALIKE:
            options[term.normalized] = ("glossary", " ".join(term.display_words()))

    scored = []
    for text, (source, shown) in options.items():
        p = prediction(span, text, word.text, vocab)
        if p is not None and p >= MIN_ALTERNATIVE:
            scored.append({"text": shown, "source": source, "prediction": round(p, 4)})
    scored.sort(key=lambda o: (-o["prediction"], o["source"] != "glossary"))
    return scored[:limit]


def _candidate(words, i, j, term_words, display, terms, log_probs, vocab, fs, duration):
    start = words[i].start if j > i else (words[i - 1].end if i else 0.0)
    end = words[j - 1].end if j > i else (words[i].start if i < len(words) else duration)
    a, b = _frames(start, end, fs, len(log_probs))
    heard = " ".join(w.text for w in words[i:j])
    p = prediction(log_probs[a:b], " ".join(term_words), heard, vocab)
    if p is None:
        return None
    return {"a_start": i, "a_end": j, "terms": terms, "standard_text": heard.lower(),
            "suggested_text": display, "start": round(start, 3), "end": round(end, 3),
            "prediction": round(p, 4), "similarity": round(_similar(" ".join(term_words), heard), 4),
            "extra_words": max(0, (j - i) - len(term_words))}


def glossary_matches(words, assisted_words, terms, log_probs, vocab, fs, duration) -> list:
    """Places where the model predicts a glossary term, integrated or suggested (see module doc)."""
    texts = [w.text for w in words]
    cands = []
    for term in terms:
        n = len(term.words)
        display = " ".join(term.display_words())
        for i in range(len(words)):
            for j in range(i + 1, min(len(words), i + n + MAX_EXTRA_WORDS) + 1):
                stretch = " ".join(texts[i:j])
                if stretch == term.normalized or _similar(term.normalized, stretch) < GLOSSARY_LOOKALIKE:
                    continue
                c = _candidate(words, i, j, term.words, display, [term.display], log_probs, vocab, fs,
                               duration)
                if c:
                    cands.append(c)
    # where the boosted beam search wrote the term, keep its wording (it may move neighbours too)
    for s in build_suggestions(words, assisted_words, terms, duration):
        span_words = s["suggested_text"].split()
        norm = " ".join(w.upper() for w in span_words)
        a, b = _frames(s["start"], s["end"], fs, len(log_probs))
        p = prediction(log_probs[a:b], norm, s["standard_text"].upper(), vocab)
        if p is not None:
            cands.append({**{k: s[k] for k in ("a_start", "a_end", "terms", "standard_text",
                                                "suggested_text", "start", "end")},
                          "prediction": round(p, 4),
                          "similarity": round(_similar(norm, s["standard_text"].upper()), 4),
                          "extra_words": 0})

    # best predictions first, preferring the shortest stretch; each place is used once
    cands.sort(key=lambda c: -(c["prediction"] - EXTRA_WORD_PENALTY * c["extra_words"]))
    chosen, used = [], set()
    for c in cands:
        if c["prediction"] < GLOSSARY_SUGGEST:
            break
        span = set(range(c["a_start"], c["a_end"])) or {("insert", c["a_start"])}
        if span & used:
            continue
        used |= span
        chosen.append(c)
    chosen.sort(key=lambda c: (c["a_start"], c["a_end"]))
    for k, c in enumerate(chosen, 1):
        c["id"] = f"g{k}"
        # written in only when the audio predicts it and the heard words look like it, too
        integrate = c["prediction"] >= GLOSSARY_INTEGRATE and c["similarity"] >= INTEGRATE_SIMILARITY
        c["status"] = "integrated" if integrate else "pending"
        del c["extra_words"]
        c["replay_start"] = round(max(0.0, c["start"] - REPLAY_PADDING_SECONDS), 3)
        c["replay_end"] = round(min(duration, c["end"] + REPLAY_PADDING_SECONDS), 3)
    return chosen


def term_status(terms, words, matches) -> list:
    texts = [w.text for w in words]
    rows = []
    for term in terms:
        found = [m for m in matches if term.display in m["terms"]]
        if find_occurrences(texts, term.words):
            status = "heard"
        elif any(m["status"] == "integrated" for m in found):
            status = "integrated"
        elif found:
            status = "suggested"
        else:
            status = "not_heard"
        best = max((m["prediction"] for m in found), default=None)
        rows.append({"term": term.display, "status": status, "prediction": best})
    return rows


def _segments(words):
    """Index ranges of sentence-like segments, split at pauses (the model has no punctuation)."""
    ranges, start = [], 0
    for i in range(1, len(words) + 1):
        if i == len(words) or words[i].start - words[i - 1].end >= SEGMENT_PAUSE_SECONDS \
                or i - start >= SEGMENT_MAX_WORDS:
            ranges.append((start, i))
            start = i
    return ranges if words else []


def transcribe(wave, terms, model, boost: float) -> dict:
    duration = len(wave) / SAMPLE_RATE
    t0 = time.perf_counter()
    scores = model.score(wave)
    lp, vocab, fs = scores.log_probs, scores.vocab, scores.frame_seconds
    t1 = time.perf_counter()

    standard = align_words(beam_decode(lp, vocab, fs).words, lp, vocab, fs)
    if terms and boost > 0:
        assisted = align_words(beam_decode(lp, vocab, fs, glossary_terms=[t.normalized for t in terms],
                                           boost=boost).words, lp, vocab, fs)
    else:
        assisted = standard
    t2 = time.perf_counter()
    matches = glossary_matches(standard, assisted, terms, lp, vocab, fs, duration) if terms else []

    words = []
    for i, w in enumerate(standard):
        flagged = w.confidence < LOW_CONFIDENCE
        words.append({"i": i, **w.to_dict(), "text": w.text.lower(), "flagged": flagged,
                      "alternatives": alternatives(w, lp, vocab, fs, terms) if flagged else []})
    t3 = time.perf_counter()

    segments = [{"start": words[a]["start"], "end": words[b - 1]["end"], "first": a, "last": b}
                for a, b in _segments(standard)]
    return {
        "duration": round(duration, 3),
        "glossary": [t.display for t in terms],
        "words": words,
        "segments": segments,
        "glossary_matches": matches,
        "terms": term_status(terms, standard, matches),
        "timing": {
            "scoring_seconds": round(t1 - t0, 3),
            "decoding_seconds": round(t2 - t1, 3),
            "review_seconds": round(t3 - t2, 3),
            "real_time_factor": round((t3 - t0) / duration, 3) if duration else None,
        },
    }
