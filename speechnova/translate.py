"""Offline English -> target-language translation with OPUS-MT (MarianMT) models.

Each language's model is loaded the first time it is used and then kept in memory.

Names the models have never seen (glossary words such as "Aniruddha") can make them loop or garble
the sentence. Words passed in ``keep`` are swapped for numeric placeholders, which the models copy
through, and put back afterwards. A sentence whose placeholder the model drops or changes is
translated once more with a second set of placeholders (101 -> 1001); a name lost both times is added
in brackets at the end.
"""

import re
import threading
from collections import OrderedDict

from .config import DEVICE, LANGUAGES

CACHE_SIZE = 512


class Translator:
    def __init__(self, languages=None, device: str = None):
        self.languages = languages or LANGUAGES
        self.device = device or DEVICE
        self._models = {}
        self._lock = threading.Lock()
        self._cache = OrderedDict()  # (lang, text) -> translation; live mode repeats itself a lot

    def _load(self, lang):
        with self._lock:
            if lang not in self._models:
                import torch
                from transformers import MarianMTModel, MarianTokenizer

                name = self.languages[lang].mt_model
                device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
                tok = MarianTokenizer.from_pretrained(name)
                model = MarianMTModel.from_pretrained(name).to(device).eval()
                self._models[lang] = (tok, model, device)
            return self._models[lang]

    def translate(self, texts, lang, keep=()) -> list:
        """Translate a list of English sentences; empty strings stay empty."""
        if lang not in self.languages:
            raise KeyError(f"Unsupported language {lang!r}.")
        if keep:
            shielded = [shield(t, keep) for t in texts]
            done = self.translate([t for t, _ in shielded], lang)
            retry = [i for i, (d, (_, names)) in enumerate(zip(done, shielded)) if lost(d, names)]
            if retry:
                again = [shield(texts[i], keep, first=1001) for i in retry]
                redone = self.translate([t for t, _ in again], lang)
                for i, d, sh in zip(retry, redone, again):
                    if len(lost(d, sh[1])) < len(lost(done[i], shielded[i][1])):
                        done[i], shielded[i] = d, sh
            return [unshield(d, names) for d, (_, names) in zip(done, shielded)]
        out = [self._cache.get((lang, t)) if t.strip() else "" for t in texts]
        todo = [i for i, r in enumerate(out) if r is None]
        if todo:
            import torch

            tok, model, device = self._load(lang)
            batch = tok([texts[i] for i in todo], return_tensors="pt", padding=True,
                        truncation=True, max_length=256).to(device)
            # unfamiliar names can send OPUS-MT into a repetition loop: block repeated 4-grams and
            # keep the output in proportion to the input
            limit = min(512, 3 * batch["input_ids"].shape[1] + 10)
            with torch.no_grad():
                generated = model.generate(**batch, num_beams=4, max_new_tokens=limit,
                                           no_repeat_ngram_size=4)
            with self._lock:
                for i, text in zip(todo, tok.batch_decode(generated, skip_special_tokens=True)):
                    out[i] = text.strip()
                    self._cache[(lang, texts[i])] = out[i]
                while len(self._cache) > CACHE_SIZE:
                    self._cache.popitem(last=False)
        return out


def _placeholders(first=101):
    for zeros in range(len(str(first)) - 2, 4):
        for d in range(1, 10):
            yield f"{d}{'0' * zeros}{d}"


# The Hindi model sometimes writes a placeholder in Devanagari digits (202 -> २०२).
_DIGITS = {str(i): f"[{i}{chr(0x966 + i)}]" for i in range(10)}


def _slot_pattern(slot: str) -> str:
    # letters glued straight after a placeholder are the model's garbled leftover of the next word
    # ("202NT" from "202 nir"), so they are replaced along with it
    return r"(?<![\d\u0966-\u096f])" + "".join(_DIGITS[c] for c in slot) + r"(?![\d\u0966-\u096f])[A-Za-z]*"


def shield(text: str, keep, first: int = 101) -> tuple:
    """Replace the ``keep`` words in ``text`` with placeholders; returns (text, {placeholder: word})."""
    names = {}
    slots = (p for p in _placeholders(first) if p not in text)
    for word in sorted({k.strip() for k in keep if k.strip()}, key=len, reverse=True):
        pattern = re.compile(r"(?<![\w'])" + re.escape(word) + r"(?![\w'])", re.IGNORECASE)
        if pattern.search(text):
            slot = next(slots, None)
            if slot is None:
                break
            text = pattern.sub(slot, text)
            names[slot] = word
    return text, names


def lost(text: str, names: dict) -> list:
    """The ``names`` whose placeholder is missing from a translation."""
    return [word for slot, word in names.items() if not re.search(_slot_pattern(slot), text)]


def unshield(text: str, names: dict) -> str:
    missing = lost(text, names)
    for slot, word in names.items():
        text = re.sub(_slot_pattern(slot), lambda _: word, text)
    return text + (f" ({', '.join(missing)})" if missing else "")
