"""CTC forced alignment of a decoded transcript, for accurate word timings and confidences.

The beam decoder keeps, for each character, the frame where its prefix was first created. With a real
(peaky) CTC model that is often an early frame where the character is still unlikely, so timings drift
early and confidences come out near zero. Re-aligning the final text with Viterbi over the frame
posteriors places each character on the frames that really emit it.
"""

import numpy as np

from clearscribe.decoder import Word

NEG = -1e30


def _run(log_probs: np.ndarray, labels: list, blank: int, keep_back: bool):
    """Viterbi over the CTC states of ``labels``: (best final state, its score, back-pointers)."""
    T = log_probs.shape[0]
    ext = [blank]
    for lab in labels:
        ext += [lab, blank]
    ext = np.array(ext)
    S = len(ext)
    # a state may be entered from two back unless it is a blank or repeats the label two back
    skip = np.zeros(S, dtype=bool)
    skip[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])

    emit = log_probs[:, ext]
    score = np.full(S, NEG)
    score[0] = emit[0, 0]
    if S > 1:
        score[1] = emit[0, 1]
    back = np.zeros((T, S), dtype=np.int8) if keep_back else None
    cols = np.arange(S)
    for t in range(1, T):
        step = np.concatenate(([NEG], score[:-1]))
        jump = np.where(skip, np.concatenate(([NEG, NEG], score[:-2])), NEG)
        best = np.stack([score, step, jump])
        choice = best.argmax(axis=0)
        if keep_back:
            back[t] = choice
        score = best[choice, cols] + emit[t]

    end = S - 1 if S == 1 or score[S - 1] >= score[S - 2] else S - 2
    return end, float(score[end]), back


def path_score(log_probs: np.ndarray, labels: list, blank: int):
    """Log-probability of the best CTC path spelling ``labels``; None if it cannot fit."""
    if not labels or len(labels) > log_probs.shape[0]:
        return None
    _, score, _ = _run(log_probs, labels, blank, keep_back=False)
    return None if score <= NEG / 2 else score


def _viterbi(log_probs: np.ndarray, labels: list, blank: int):
    """Most likely CTC path for ``labels``; returns the label index (or -1 for blank) per frame."""
    end, score, back = _run(log_probs, labels, blank, keep_back=True)
    if score <= NEG / 2:
        return None  # the text cannot fit in this many frames
    path = np.empty(log_probs.shape[0], dtype=int)
    s = end
    for t in range(log_probs.shape[0] - 1, -1, -1):
        path[t] = s
        s -= int(back[t, s])
    return np.where(path % 2 == 1, (path - 1) // 2, -1)


def align_words(words, log_probs: np.ndarray, vocab, frame_seconds: float) -> list:
    """Re-time decoder ``Word`` objects; confidence = least certain character of the word, where each
    character's certainty is its highest posterior over the frames it is aligned to."""
    if not words:
        return []
    char_id = {lab: i for i, lab in enumerate(vocab.labels)}
    labels, spans = [], []  # spans: (first, last) label index of each word
    for wi, w in enumerate(words):
        if wi:
            labels.append(vocab.delimiter_id)
        spans.append((len(labels), len(labels) + len(w.text) - 1))
        labels.extend(char_id[ch] for ch in w.text)
    if len(labels) > log_probs.shape[0]:
        return words
    frame_label = _viterbi(log_probs, labels, vocab.blank_id)
    if frame_label is None:
        return words

    probs = np.exp(log_probs)
    best = np.zeros(len(labels))
    first = np.full(len(labels), -1)
    last = np.full(len(labels), -1)
    for t, li in enumerate(frame_label):
        if li < 0:
            continue
        best[li] = max(best[li], probs[t, labels[li]])
        if first[li] < 0:
            first[li] = t
        last[li] = t

    out = []
    for w, (a, b) in zip(words, spans):
        out.append(Word(w.text, float(first[a] * frame_seconds), float((last[b] + 1) * frame_seconds),
                        float(best[a:b + 1].min())))
    return out
