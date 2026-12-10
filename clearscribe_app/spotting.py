"""Aggressive name spotting (optional, experimental): more ways for a glossary term to match the audio.

From the Group 9 interview glossary v2. Indian names are spelled and pronounced in many ways, and
accented speech often runs words together, so besides the term as typed the audio is also checked for:

1. spelling variants of each word, from sound rules (GULSHAN ~ GULSAN, HASANA ~ HASAN, VILAS ~ WILAS);
2. acronyms as spoken letters (EPFO ~ "E P F O" ~ "EE PEE EF O") for terms typed in capitals;
3. the term at the start or end of one longer transcript word (HINDEFILM -> Hindi film).

The term is always written as the user typed it; the variant only decides whether the audio fits.
"""

import re

MAX_VARIANTS = 12          # per word
SPOT_MAX_DIST = 0.7        # loosest spelling distance for a stretch to be scored
SPLIT_MAX_DIST = 0.4       # spelling distance for the term inside a longer word
SPOT_MARGIN = 1.0          # the term must explain the audio this much better (nats) to be written in
SPOT_DIST = 0.3            # ... and be spelled about the same
SPOT_MIN_LETTERS = 4

# substitutions that keep (roughly) the same sound in Indian / English spellings; one at a time
_VAR_RULES = [("SH", "S"), ("S", "SH"), ("TH", "T"), ("T", "TH"), ("DH", "D"), ("D", "DH"), ("BH", "B"),
              ("KH", "K"), ("GH", "G"), ("PH", "F"), ("V", "W"), ("W", "V"), ("EE", "I"), ("I", "EE"),
              ("OO", "U"), ("U", "OO"), ("AA", "A"), ("A", "E"), ("E", "A"), ("I", "E"), ("E", "I"), ("O", "U"),
              ("U", "O"), ("Y", "I"), ("C", "K"), ("K", "C"), ("J", "Z"), ("Z", "J"), ("T", "D"), ("D", "T")]
_LETTER_NAMES = {"A": "A", "B": "BEE", "C": "SEE", "D": "DEE", "E": "E", "F": "EF", "G": "GEE", "H": "AITCH",
                 "I": "I", "J": "JAY", "K": "KAY", "L": "EL", "M": "EM", "N": "EN", "O": "O", "P": "PEE",
                 "Q": "QUEUE", "R": "AR", "S": "ES", "T": "TEE", "U": "YOU", "V": "VEE", "W": "DOUBLE YOU",
                 "X": "EX", "Y": "WHY", "Z": "ZED"}
_KEY_RULES = [("PH", "F"), ("BH", "B"), ("DH", "D"), ("TH", "T"), ("KH", "K"), ("GH", "G"), ("JH", "J"),
              ("SH", "S"), ("CH", "S"), ("CK", "K"), ("Q", "K"), ("C", "K"), ("Z", "S"), ("W", "V"), ("X", "KS"),
              ("Y", "I"), ("E", "I"), ("O", "U"), ("H", "")]


def letters(text: str) -> str:
    return text.replace(" ", "").replace("'", "")


def sound_key(s: str) -> str:
    """Rough sound key: GULSHAN ~ GULCHEN, VILAS ~ WILAS, PRADESH ~ PRADES."""
    for a, b in _KEY_RULES:
        s = s.replace(a, b)
    return re.sub(r"(.)\1+", r"\1", s)


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def spelling_distance(a: str, b: str) -> float:
    """Normalised edit distance (0 = same), the smaller of spelling and sound key."""
    d1 = levenshtein(a, b) / max(len(a), len(b), 1)
    ka, kb = sound_key(a), sound_key(b)
    return min(d1, levenshtein(ka, kb) / max(len(ka), len(kb), 1))


def word_variants(w: str, k: int = MAX_VARIANTS) -> list:
    """Spellings of one word that sound about the same (the word itself excluded), most likely first."""
    out = []

    def add(v):
        v = re.sub(r"[^A-Z']", "", v)
        if v and v != w and v not in out and len(v) >= 2:
            out.append(v)
    if len(w) >= 4 and w.endswith("A"):  # final schwa: HASANA ~ HASAN
        add(w[:-1])
    add(re.sub(r"(.)\1+", r"\1", w))   # doubled letters: PATTABHIRAM ~ PATABHIRAM
    for a, b in _VAR_RULES:
        if a not in w:
            continue
        add(w.replace(a, b))
        for m in re.finditer(a, w):
            add(w[:m.start()] + b + w[m.end():])
        if len(out) >= 3 * k:
            break
    return out[:k]


def is_acronym(display: str, word: str) -> bool:
    typed = re.sub(r"[^A-Za-z]", "", display)
    return 2 <= len(word) <= 6 and (typed.isupper() or not re.search(r"[AEIOU]", word))


def term_forms(term) -> list:
    """Letter sequences the audio may match for a term: as typed, one word varied, acronym letters."""
    words = list(term.words)
    forms = [term.normalized]
    for i, w in enumerate(words):
        for v in word_variants(w):
            forms.append(" ".join(words[:i] + [v] + words[i + 1:]))
    if len(words) == 1 and is_acronym(term.display, words[0]):
        forms.append(" ".join(words[0]))
        forms.append(" ".join(_LETTER_NAMES[c] for c in words[0] if c in _LETTER_NAMES))
    return list(dict.fromkeys(forms))


def stretch_distance(stretch: str, forms) -> float:
    return min(spelling_distance(letters(stretch), letters(f)) for f in forms)


def split_candidates(word: str, term, forms) -> list:
    """(rest, side, distance): the term at the start ("pre") or end ("suf") of a longer word."""
    tl = letters(term.normalized)
    if term.normalized in word or len(word) < len(tl) + 2:
        return []
    out = []
    for p in range(max(len(tl) - 2, 2), min(len(tl) + 3, len(word) - 1)):
        for piece, rest, side in ((word[:p], word[p:], "pre"), (word[-p:], word[:-p], "suf")):
            if len(rest) < 2:
                continue
            d = min(spelling_distance(piece, letters(f)) for f in forms)
            if d <= SPLIT_MAX_DIST:
                out.append((rest, side, d))
    return out


def long_enough(term, forms) -> bool:
    n = len(letters(term.normalized))
    return n >= SPOT_MIN_LETTERS or (len(term.words) == 1 and n >= 2 and len(forms) > 1)
