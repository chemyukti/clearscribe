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
   the term are written into the transcript ("apply" mode); others with at least
   ``GLOSSARY_SUGGEST`` wait for review. In "suggest" mode nothing is written in until accepted.
   Each can be replayed, and reverted or accepted.
4. Optional aggressive spotting (``spotting.py``) also scores spelling variants, acronyms as
   spoken letters and terms run together with the next or previous word.
5. A term that changes several heard words (GOSHEN COME -> Gulshan Kumar) is split into one part
   per changed word, so each word can be accepted or undone on its own; the parts share a group.

Every word gets an error risk (``risk.py``); risky words are flagged, with replacement options
scored the same way: other spellings the frame posteriors nearly support (the runner-up character at
the least certain frames) and look-alike glossary words. The user can also type a replacement.
"""

import re
import time
from difflib import SequenceMatcher

import numpy as np

from clearscribe.config import SAMPLE_RATE
from clearscribe.decoder import beam_decode
from clearscribe.glossary import build_suggestions, find_occurrences

from . import spotting
from .align import align_words, path_score
from .config import (FLAG_THRESHOLD, GLOSSARY_INTEGRATE, GLOSSARY_SUGGEST, MAX_ALTERNATIVES,
                     MIN_ALTERNATIVE, MIN_FLAG_THRESHOLD, REPLAY_PADDING_SECONDS, SEGMENT_MAX_WORDS,
                     SEGMENT_PAUSE_SECONDS)
from .risk import word_risk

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
    span = log_probs[a:b]
    forms = [" ".join(term_words)] if isinstance(term_words, (list, tuple)) else term_words["forms"]
    base = _text_score(span, heard, vocab)
    best = max((s for s in (_text_score(span, f, vocab) for f in forms) if s is not None), default=None)
    if base is None or best is None:
        return None
    p = float(np.exp(-max(0.0, base - best) / max(1, len(span))))
    n_words = len(forms[0].split())
    return {"a_start": i, "a_end": j, "terms": terms, "standard_text": heard.lower(),
            "suggested_text": display, "start": round(start, 3), "end": round(end, 3),
            "prediction": round(p, 4), "support": round(best - base, 2),
            "similarity": round(_similar(forms[0], heard), 4), "kind": "glossary",
            "extra_words": max(0, (j - i) - n_words)}


def _spotted(words, term, display, log_probs, vocab, fs, duration) -> list:
    """Aggressive spotting candidates for one term (spelling variants, acronyms, run-together words)."""
    texts = [w.text for w in words]
    forms = spotting.term_forms(term)
    if not spotting.long_enough(term, forms):
        return []
    n, tl = len(term.words), spotting.letters(term.normalized)
    out = []
    for i in range(len(words)):
        for j in range(i + 1, min(len(words), i + n + MAX_EXTRA_WORDS) + 1):
            stretch = " ".join(texts[i:j])
            if term.normalized in stretch or not 0.5 <= len(spotting.letters(stretch)) / len(tl) <= 2.0:
                continue
            d = spotting.stretch_distance(stretch, forms)
            if d > spotting.SPOT_MAX_DIST:
                continue
            c = _candidate(words, i, j, {"forms": forms}, display, [term.display], log_probs, vocab, fs,
                           duration)
            if c:
                out.append({**c, "kind": "spot", "distance": round(d, 4)})
        for rest, side, d in spotting.split_candidates(texts[i], term, forms):
            joined = [f"{f} {rest}" if side == "pre" else f"{rest} {f}" for f in forms]
            shown = f"{display} {rest.lower()}" if side == "pre" else f"{rest.lower()} {display}"
            c = _candidate(words, i, i + 1, {"forms": joined}, shown, [term.display], log_probs, vocab, fs,
                           duration)
            if c:
                out.append({**c, "kind": "spot", "distance": round(d, 4), "extra_words": 0})
    return out


def _integrate(c) -> bool:
    """Written in only when the audio predicts it and the heard words look like it, too."""
    if c["prediction"] >= GLOSSARY_INTEGRATE and c["similarity"] >= INTEGRATE_SIMILARITY:
        return True
    return (c.get("kind") == "spot" and c["support"] >= spotting.SPOT_MARGIN
            and c["distance"] <= spotting.SPOT_DIST)


def _split_parts(c, words) -> list:
    """One match per changed heard word (see module doc, step 5); unchanged words join a neighbour."""
    heard = [w.text for w in words[c["a_start"]:c["a_end"]]]
    shown = c["suggested_text"].split()
    norm = [re.sub(r"[^A-Z']", "", w.upper()) for w in shown]
    if len(heard) + len(shown) < 3:
        return [c]
    parts, pending_equal = [], None
    for tag, i1, i2, j1, j2 in SequenceMatcher(a=heard, b=norm, autojunk=False).get_opcodes():
        if tag == "equal":
            if parts:
                parts[-1] = (parts[-1][0], i2, parts[-1][2], j2)
            else:
                pending_equal = (i1, i2, j1, j2)
            continue
        new = ([(i1 + k, i1 + k + 1, j1 + k, j1 + k + 1) for k in range(i2 - i1)]
               if tag == "replace" and i2 - i1 == j2 - j1 else [(i1, i2, j1, j2)])
        if pending_equal and not parts:
            new[0] = (pending_equal[0], new[0][1], pending_equal[2], new[0][3])
            pending_equal = None
        parts += new
    if len(parts) < 2:
        return [c]
    out = []
    for k, (i1, i2, j1, j2) in enumerate(parts, 1):
        a, b = c["a_start"] + i1, c["a_start"] + i2
        out.append({**c, "id": f"{c['id']}.{k}", "group": c["id"], "part": k, "n_parts": len(parts),
                    "group_text": [c["standard_text"], c["suggested_text"]],
                    "a_start": a, "a_end": b, "standard_text": " ".join(heard[i1:i2]).lower(),
                    "suggested_text": " ".join(shown[j1:j2]),
                    "start": round(words[a].start, 3) if b > a else c["start"],
                    "end": round(words[b - 1].end, 3) if b > a else c["end"]})
    return out


def glossary_matches(words, assisted_words, terms, log_probs, vocab, fs, duration, mode="apply",
                     aggressive=False) -> list:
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
        if aggressive:
            cands += _spotted(words, term, display, log_probs, vocab, fs, duration)
    # where the boosted beam search wrote the term, keep its wording (it may move neighbours too)
    for s in build_suggestions(words, assisted_words, terms, duration):
        span_words = s["suggested_text"].split()
        norm = " ".join(w.upper() for w in span_words)
        a, b = _frames(s["start"], s["end"], fs, len(log_probs))
        cand = _text_score(log_probs[a:b], norm, vocab)
        base = _text_score(log_probs[a:b], s["standard_text"].upper(), vocab)
        if cand is not None and base is not None:
            p = float(np.exp(-max(0.0, base - cand) / max(1, b - a)))
            cands.append({**{k: s[k] for k in ("a_start", "a_end", "terms", "standard_text",
                                                "suggested_text", "start", "end")},
                          "prediction": round(p, 4), "support": round(cand - base, 2), "kind": "glossary",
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
    out = []
    for k, c in enumerate(chosen, 1):
        c["id"] = f"g{k}"
        c["status"] = "integrated" if mode == "apply" and _integrate(c) else "pending"
        del c["extra_words"]
        for part in _split_parts(c, words):
            part["replay_start"] = round(max(0.0, part["start"] - REPLAY_PADDING_SECONDS), 3)
            part["replay_end"] = round(min(duration, part["end"] + REPLAY_PADDING_SECONDS), 3)
            out.append(part)
    return out


def term_status(terms, words, matches) -> list:
    """Per term: heard as typed, written in, suggested or not heard. ``words``: Words or upper-case texts."""
    texts = [w if isinstance(w, str) else w.text for w in words]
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


def boosted_view(words, assisted) -> list:
    """The glossary-boosted decode, each word marked where it differs from the standard one."""
    diff = set()
    sm = SequenceMatcher(a=[w.text for w in words], b=[w.text for w in assisted], autojunk=False)
    for tag, _, _, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            diff.update(range(j1, j2))
    return [{"text": w.text.lower(), "start": round(w.start, 3), "end": round(w.end, 3), "diff": j in diff}
            for j, w in enumerate(assisted)]


def transcribe(wave, terms, model, boost: float, mode: str = "apply", aggressive: bool = False) -> dict:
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
    matches = glossary_matches(standard, assisted, terms, lp, vocab, fs, duration, mode,
                               aggressive) if terms else []

    risks, risk_model = word_risk(standard, lp, vocab, fs)
    words = []
    for i, (w, risk) in enumerate(zip(standard, risks)):
        words.append({"i": i, **w.to_dict(), "text": w.text.lower(), "risk": risk,
                      "flagged": risk >= FLAG_THRESHOLD,
                      "alternatives": alternatives(w, lp, vocab, fs, terms) if risk >= MIN_FLAG_THRESHOLD else []})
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
        "boosted": boosted_view(standard, assisted) if terms else [],
        "mode": mode,
        "aggressive": bool(aggressive),
        "risk_model": risk_model,
        "flag_threshold": FLAG_THRESHOLD,
        "timing": {
            "scoring_seconds": round(t1 - t0, 3),
            "decoding_seconds": round(t2 - t1, 3),
            "review_seconds": round(t3 - t2, 3),
            "real_time_factor": round((t3 - t0) / duration, 3) if duration else None,
        },
    }
