"""Learning mode: the learner reads an English sentence aloud and gets word-by-word feedback.

The recording is transcribed without knowing the target sentence, then the recognized words are
aligned with the target words. Each target word is marked:

  correct  -- heard as written, with good confidence
  unclear  -- heard as written, but the model was unsure (low confidence)
  close    -- heard as a similar word (e.g. "tree" for "three")
  wrong    -- heard as a different word
  missed   -- not heard at all

Words the learner added are listed as ``extra``.
"""

from difflib import SequenceMatcher

from clearscribe.glossary import normalize

from .config import LOW_CONFIDENCE

PRACTICE = [
    {"level": "Beginner", "text": "Good morning, how are you?"},
    {"level": "Beginner", "text": "Thank you very much."},
    {"level": "Beginner", "text": "Where is the railway station?"},
    {"level": "Beginner", "text": "How much does this cost?"},
    {"level": "Beginner", "text": "I would like a cup of tea."},
    {"level": "Intermediate", "text": "Could you please speak a little more slowly?"},
    {"level": "Intermediate", "text": "I am looking for a good hotel near the market."},
    {"level": "Intermediate", "text": "What time does the next bus leave for the airport?"},
    {"level": "Intermediate", "text": "My friend and I are visiting the city for three days."},
    {"level": "Intermediate", "text": "Can you show me the way to the nearest hospital?"},
    {"level": "Advanced", "text": "The weather was so pleasant that we decided to walk along the river."},
    {"level": "Advanced", "text": "Learning a new language opens the door to another way of thinking."},
    {"level": "Advanced", "text": "Although the train was delayed, we still reached the museum before it closed."},
    {"level": "Advanced", "text": "She explained the problem clearly, and everyone in the room understood."},
]

WEIGHTS = {"correct": 1.0, "unclear": 0.6, "close": 0.5, "wrong": 0.0, "missed": 0.0}
CLOSE_SIMILARITY = 0.6


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(a=a, b=b, autojunk=False).ratio()


def _align(target, heard):
    """Word-level edit-distance alignment; substitutions are cheaper for similar words."""
    n, m = len(target), len(heard)
    cost = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        cost[i][0] = float(i)
    for j in range(1, m + 1):
        cost[0][j] = float(j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub = 0.0 if target[i - 1] == heard[j - 1] else 1.5 - similarity(target[i - 1], heard[j - 1])
            cost[i][j] = min(cost[i - 1][j - 1] + sub, cost[i - 1][j] + 1, cost[i][j - 1] + 1)

    pairs, i, j = [], n, m
    while i or j:
        if i and j:
            sub = 0.0 if target[i - 1] == heard[j - 1] else 1.5 - similarity(target[i - 1], heard[j - 1])
            if cost[i][j] == cost[i - 1][j - 1] + sub:
                pairs.append((i - 1, j - 1))
                i, j = i - 1, j - 1
                continue
        if i and cost[i][j] == cost[i - 1][j] + 1:
            pairs.append((i - 1, None))
            i -= 1
        else:
            pairs.append((None, j - 1))
            j -= 1
    return pairs[::-1]


def assess(target_text: str, words, low_confidence: float = LOW_CONFIDENCE) -> dict:
    """Compare the recognized ``words`` (decoder Word objects) with the target sentence."""
    shown = target_text.split()
    target = [normalize(w) for w in shown]
    keep = [i for i, w in enumerate(target) if w]  # drop pure punctuation tokens
    shown, target = [shown[i] for i in keep], [target[i] for i in keep]
    heard = [w.text for w in words]

    results, extra = [], []
    for ti, hi in _align(target, heard):
        if ti is None:
            w = words[hi]
            extra.append({"text": w.text.lower(), "start": round(w.start, 3), "end": round(w.end, 3)})
            continue
        row = {"word": shown[ti], "heard": None, "start": None, "end": None, "confidence": None}
        if hi is None:
            row["status"] = "missed"
        else:
            w = words[hi]
            row.update(heard=w.text.lower(), start=round(w.start, 3), end=round(w.end, 3),
                       confidence=round(w.confidence, 4))
            if w.text == target[ti]:
                row["status"] = "correct" if w.confidence >= low_confidence else "unclear"
            elif similarity(w.text, target[ti]) >= CLOSE_SIMILARITY:
                row["status"] = "close"
            else:
                row["status"] = "wrong"
        results.append(row)

    total = len(results)
    earned = sum(WEIGHTS[r["status"]] for r in results)
    score = round(100 * max(0.0, earned - 0.5 * len(extra)) / total) if total else 0
    counts = {k: sum(r["status"] == k for r in results) for k in WEIGHTS}
    return {
        "target": target_text,
        "heard": " ".join(w.text.lower() for w in words),
        "score": score,
        "words": results,
        "extra": extra,
        "counts": counts,
        "feedback": feedback(score, results, extra),
    }


def feedback(score, results, extra) -> str:
    if not results:
        return "There is nothing to practise in this sentence."
    if not any(r["heard"] for r in results):
        return "I couldn't hear the sentence. Check your microphone and try again a little louder."
    trouble = [r["word"].strip(".,?!;:") for r in results if r["status"] in ("wrong", "missed", "close")]
    unsure = [r["word"].strip(".,?!;:") for r in results if r["status"] == "unclear"]
    if score >= 90 and not trouble:
        msg = "Excellent! That was clear and easy to understand."
    elif score >= 70:
        msg = "Good job. You're nearly there."
    elif score >= 40:
        msg = "Keep going: some words weren't clear yet."
    else:
        msg = "Let's try again. Listen to the sentence first, then read it slowly."
    if trouble:
        msg += " Practise: " + ", ".join(f'"{w}"' for w in trouble[:5]) + "."
    if unsure:
        msg += " Say more clearly: " + ", ".join(f'"{w}"' for w in unsure[:5]) + "."
    if extra:
        msg += " Some extra words were heard; read only the sentence."
    return msg
