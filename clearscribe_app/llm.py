"""Optional LLM correction of flagged words (from the Group 9 app). The app works the same without it.

What the LLM sees (never the audio, never the confident words):
  * the transcript, segment by segment, with the flagged words marked by their index
  * for each flagged word: its error risk and the replacement options the app prepared (other
    spellings the audio nearly supports, look-alike glossary words)
  * the user's glossary
What it may do: for each flagged word, keep it or replace it by one of its options or a glossary
term; a word from outside those lists only when the context clearly needs it ("free"). Every change
is a suggestion with its source: the page shows it in purple and it can be undone.

Provider, chosen with environment variables:
  LLM_PROVIDER=anthropic   ANTHROPIC_API_KEY=...   LLM_MODEL=claude-opus-5-5   (needs the anthropic package)
  LLM_PROVIDER=openrouter  OPENROUTER_API_KEY=...  LLM_MODEL=google/gemma-4-31b-it:free  LLM_FALLBACK=...
  LLM_PROVIDER=none, or no key: the step is switched off.
Without LLM_PROVIDER, Anthropic is used when its key is set, else OpenRouter when its key is set.
CLEARSCRIBE_APP_ENV_FILE may name a KEY=VALUE file to read these from (real variables win).
"""

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODELS = {"anthropic": "claude-opus-5-5", "openrouter": "google/gemma-4-31b-it:free"}
DEFAULT_FALLBACKS = {"openrouter": "nvidia/nemotron-3.5-lightning:free"}
KEYS = {"anthropic": "ANTHROPIC_API_KEY", "openrouter": "OPENROUTER_API_KEY"}
MAX_FLAGGED = 200          # flagged words sent in one request
MAX_SEGMENT_WORDS = 400    # longest segment sent

SYSTEM = """You correct speech-recognition errors in English transcripts of interviews, often with Indian speakers.
You receive one or more segments. In each, some words are FLAGGED as possibly wrong; each flagged word comes with
alternatives that the recogniser itself considered, and the interviewer's glossary of expected names/places/terms.
Rules:
- Only consider the flagged words (by index). Never change any other word.
- For each flagged word: keep it, or replace it with ONE of its alternatives or a glossary term, choosing what makes
  the sentence correct and natural. A replacement may be several words (e.g. a glossary term) or empty (delete).
- Use a word that is not in the alternatives or the glossary only if the context makes it clearly necessary; then set
  "source": "free". Otherwise "source" is "alt" or "glossary".
- If unsure, keep the word (do not list it).
Reply with JSON only, no prose: {"fixes": [{"seg": <segment id>, "i": <word index>, "new": "<replacement>", "source": "alt|glossary|free"}]}"""


def load_env(path=None) -> None:
    """Read KEY=VALUE lines into os.environ (existing variables win). Values are never printed."""
    path = path or os.environ.get("CLEARSCRIBE_APP_ENV_FILE")
    if not path or not Path(path).is_file():
        return
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^A-Z' ]", " ", str(text).upper())).strip()


def _segment_text(seg: dict) -> str:
    lines = [f"Segment {seg['id']}:",
             " ".join(w if i not in seg["flags"] else f"[{i}:{w}]" for i, w in enumerate(seg["words"]))]
    for i, f in sorted(seg["flags"].items()):
        alts = ", ".join(f["alts"]) or "-"
        lines.append(f"  flagged {i} '{seg['words'][i]}' (risk {f['risk']:.0%}): alternatives {alts}")
    return "\n".join(lines)


def build_prompt(segs: list, glossary: list) -> str:
    g = ", ".join(glossary) if glossary else "(none)"
    return f"Glossary: {g}\n\n" + "\n\n".join(_segment_text(s) for s in segs)


def parse_reply(text: str, segs: list, glossary: list) -> list:
    """Robust JSON extraction + validation: only flagged indices; the source is checked against the lists."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    by_id = {str(s["id"]): s for s in segs}
    gl = {_norm(g) for g in glossary}
    out, seen = [], set()
    for f in data.get("fixes", []) if isinstance(data, dict) else []:
        try:
            seg, i = by_id.get(str(f["seg"])), int(f["i"])
        except (KeyError, TypeError, ValueError):
            continue
        if seg is None or i not in seg["flags"] or (seg["id"], i) in seen:
            continue
        new = _norm(f.get("new", ""))
        if new == seg["words"][i]:
            continue
        seen.add((seg["id"], i))
        src = ("alt" if new in seg["flags"][i]["alts"] else "glossary" if new in gl
               else "delete" if not new else "free")
        out.append({"seg": seg["id"], "i": i, "old": seg["words"][i], "new": new, "source": src})
    return out


def _anthropic_installed() -> bool:
    try:
        import anthropic  # noqa: F401
        return True
    except ImportError:
        return False


class LLMCorrector:
    def __init__(self, provider=None, model=None, fallback=None, timeout: float = 45.0):
        load_env()
        env = os.environ
        if provider is None:
            provider = env.get("LLM_PROVIDER") or (
                "anthropic" if env.get("ANTHROPIC_API_KEY") and _anthropic_installed()
                else "openrouter" if env.get("OPENROUTER_API_KEY") else "none")
        self.provider = provider.lower()
        self.model = model or env.get("LLM_MODEL") or DEFAULT_MODELS.get(self.provider)
        self.fallback = fallback if fallback is not None else (
            env.get("LLM_FALLBACK") or DEFAULT_FALLBACKS.get(self.provider))
        self.timeout = timeout
        key = KEYS.get(self.provider)
        self.enabled = bool(key and env.get(key)) and (self.provider != "anthropic" or _anthropic_installed())
        self.status = "ready" if self.enabled else "off (no LLM provider or key configured)"
        self.limit_hit = False
        self._lock = threading.Lock()

    def describe(self) -> str:
        if not self.enabled:
            return "LLM correction: off"
        fb = f", fallback {self.fallback}" if self.fallback and self.provider == "openrouter" else ""
        return f"LLM correction: {self.provider} · {self.model}{fb} · {self.status}"

    # ---------- providers ----------
    def _openrouter(self, model: str, prompt: str) -> str:
        body = json.dumps({
            "model": model, "temperature": 0, "max_tokens": 3000,
            # reasoning off: free reasoning models otherwise spend every token thinking and return no answer
            "reasoning": {"enabled": False},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        }).encode()
        req = urllib.request.Request(OPENROUTER_URL, data=body, method="POST", headers={
            "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
            "Content-Type": "application/json", "X-Title": "ClearScribe"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            try:
                err = json.loads(e.read().decode()).get("error", {})
            except ValueError:
                err = {}
            text = json.dumps(err).lower()
            if "upstream" in text or "provider" in text:  # the free model's shared pool is busy: retry later
                raise RuntimeError("busy upstream (429)")
            raise RuntimeError("rate limit: " + str(err.get("message", ""))[:80])  # this key's own limit
        return data["choices"][0]["message"].get("content") or ""

    def _anthropic(self, model: str, prompt: str) -> str:
        import anthropic
        client = anthropic.Anthropic(timeout=self.timeout)
        # A request the safety classifiers decline is re-run on a fallback model inside the same call.
        resp = client.beta.messages.create(
            model=model, max_tokens=4000, system=SYSTEM,
            output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            messages=[{"role": "user", "content": prompt}])
        if resp.stop_reason == "refusal":
            raise RuntimeError("the model declined the request")
        return "".join(b.text for b in resp.content if b.type == "text")

    def complete(self, prompt: str, retries: int = 1, wait: float = 8.0):
        """One completion; a busy free model is retried after ``wait`` s, then the fallback model is tried."""
        if not self.enabled or self.limit_hit:
            return None
        call = self._openrouter if self.provider == "openrouter" else self._anthropic
        models = [self.model] + ([self.fallback] if self.fallback and self.provider == "openrouter" else [])
        for model in models:
            for attempt in range(retries + 1):
                try:
                    t0 = time.time()
                    out = call(model, prompt)
                    self.status = f"ok ({model}, {time.time() - t0:.1f} s)"
                    return out
                except Exception as e:  # network, timeout, busy model, bad reply: retry, then the fallback
                    self.status = f"failed ({model}: {type(e).__name__}: {str(e)[:70]})"
                    if str(e).startswith("rate limit"):
                        self.limit_hit = True
                        self.status = "the free-tier limit of this key was reached: LLM correction paused"
                        return None
                    if "busy" in str(e) and attempt < retries:
                        time.sleep(wait)
                        continue
                    break
        return None

    def correct(self, segs: list, glossary: list) -> list:
        """segs: [{"id", "words": [...], "flags": {i: {"alts": [...], "risk": p}}}].
        Returns validated fixes ([] when off or failed)."""
        segs = [s for s in segs if s["flags"]]
        if not segs:
            return []
        prompt = build_prompt(segs, glossary)
        with self._lock:  # one request at a time per server (free tiers allow little concurrency)
            reply = self.complete(prompt)
        return parse_reply(reply, segs, glossary) if reply else []


def segments_from_transcript(words: list, segments: list, threshold: float) -> tuple:
    """Turn the page's transcript into LLM segments. ``words``: [{"text", "risk", "alternatives",
    "locked"}] as the page shows them (an empty text is a word hidden by a glossary term or deleted);
    ``segments``: [{"first", "last"}]. Returns (segs, map (seg id, index in segment) -> word index)."""
    segs, where, n = [], {}, 0
    for k, s in enumerate(segments):
        a, b = int(s["first"]), int(s["last"])
        if not 0 <= a < b <= len(words) or b - a > MAX_SEGMENT_WORDS:
            raise ValueError("Bad segment range.")
        texts, flags = [], {}
        for g in range(a, b):
            w = words[g]
            text = _norm(w.get("text", ""))
            if not text:
                continue
            i = len(texts)
            texts.append(text)
            risk = float(w.get("risk") or 0)
            if risk < threshold or w.get("locked") or n >= MAX_FLAGGED:
                continue
            alts = [_norm(o.get("text", "")) for o in (w.get("alternatives") or []) if isinstance(o, dict)]
            flags[i] = {"risk": risk, "alts": [x for x in dict.fromkeys(alts) if x and x != text][:6]}
            where[(k, i)] = g
            n += 1
        if texts:
            segs.append({"id": k, "words": texts, "flags": flags})
    return segs, where
