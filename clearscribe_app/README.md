---
title: ClearScribe
emoji: 🎧
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
short_description: Noise-robust English transcription with glossary prediction
models:
  - kumargulshan/wav2vec2-base-ls960-noise-robust
  - Helsinki-NLP/opus-mt-en-hi
  - Helsinki-NLP/opus-mt-en-fr
  - Helsinki-NLP/opus-mt-en-de
  - Helsinki-NLP/opus-mt-en-es
---

# ClearScribe: transcription app

Built on the noise-robust English model
[`kumargulshan/wav2vec2-base-ls960-noise-robust`](https://huggingface.co/kumargulshan/wav2vec2-base-ls960-noise-robust).

The features of the Group 9 app (live microphone transcription, glossary apply/suggest modes,
aggressive spotting, the word-error detector, optional LLM correction, word-wise review of
multi-word glossary changes, JSON export) are built into this Flask app.

## How it works

1. **Glossary (optional, up to 20 words).** Before recording or uploading, list names, places or
   terms you expect to hear, one per line. Each word is shown as a chip; its × removes it.
   * **Mode.** *Written in*: glossary words the audio clearly supports go straight into the
     transcript (each can be undone). *Only suggested*: every glossary word waits for review.
   * **Aggressive spotting** also tries spelling variants (Shivaji / Sivaji, Kumar / Koomar),
     acronyms spoken as letters (IIT as "I I T") and a term run together with the next or previous
     word ("sivajipark" → "Shivaji park").
   * **Ask the LLM about flagged words** (only shown when an LLM is configured, see below).
2. **Audio.**
   * **● Live**: the transcript grows while you speak. The browser sends the audio every second;
     the server cuts it into 6–15 s segments at pauses between words (from the model's own word
     timings, or the loudness as a fallback) and runs each segment through the full pipeline, with
     4 s of audio before and 1 s after it as context. The words not yet in a segment are shown as a
     "listening…" preview.
   * **Upload** a file (wav, flac, ogg, mp3, up to 50 MB), or try one of the two **examples**
     (LibriSpeech test-clean, clean and with white noise at 5 dB; glossary "Lady Vavasour, Talmash").
3. **Review.** The transcript comes back with:
   * **Glossary words written in by prediction** (green) and **glossary words to review** (amber).
     A term that changes several heard words (GOSHEN COME → Gulshan Kumar) is shown as one review
     item with a row per word, so each word, or the whole term, can be accepted or undone.
   * **Flagged words**: every word gets an **error risk** from the word-error detector (below).
     Red words (risk ≥ 70 % and the slider) are *likely wrong*, amber ones should be *checked*.
     The **flag sensitivity** slider (10–90 %) sets the risk at which words are flagged. Each has ▶
     replay, the model's other readings and look-alike glossary words with their predicted
     likelihood, and a box to type your own wording.
   * **LLM suggestions** (purple), when enabled.
   * **Your own edits**, which can each be undone.
4. **Edit any word.** Click a word in the transcript to replay it, type a new wording or
   **delete** it. Deleted words are shown struck through, can be restored, and are left out of the
   downloads.
5. **Download** the reviewed transcript as `.txt`, `.srt` or `.json` (every word with its timing,
   risk, edit and LLM fix, the glossary decisions and timings), with an optional translation
   (Hindi, French, German or Spanish) next to each sentence, and the **recording** itself (WAV for
   live recordings). A stats line shows the audio length, words, flagged words, edits, segments
   and processing speed; a fold-out shows the glossary-boosted decode for comparison.
6. **Delete recording** clears the audio, transcript and review so you can start again. Audio is
   processed in memory on the server and never stored.

### How glossary words enter the transcript (prediction)

The audio is scored once by the wav2vec 2.0 CTC model. For every stretch of the transcript that
looks like a glossary word (and for stretches the glossary-boosted decoder rewrote), ClearScribe
asks the model how well each spelling fits the **same audio frames**: the best CTC path score of
the glossary word against the best path score of what was heard, averaged per frame:

```
prediction = exp(-max(0, score(heard) - score(glossary word)) / frames)
```

1.0 means the audio supports the glossary word at least as well as what was heard.

* prediction ≥ 0.6 and the spellings are similar → the word is **integrated** (written in).
* prediction ≥ 0.4 → it is **suggested** for review.
* lower → it stays out; the glossary chip says *not heard*.

Every integrated word can be replayed and undone. Flagged-word alternatives use the same score:
runner-up characters at the frames the model was least sure of, plus look-alike glossary words.

Word timings and confidences come from CTC forced alignment of the final text against the frame
posteriors (`align.py`), so replay windows line up with the audio.

### Word-error detector

Each word's error risk comes from the Group 9 detector: a gradient-boosted classifier (258 trees)
over 14 features per word: its frame posteriors (mean, minimum, relative to the utterance), length,
duration, position, the LibriSpeech 3-gram language model's unigram probability, and the same for
its neighbours. The trained model is shipped as `assets/error_detector.npz` and evaluated with
numpy (`tools/export_detector.py` converted it from the scikit-learn file; the results are
identical). The unigram table is read from the OpenSLR 11 language model by `download_models.py`
(about 40 MB of the start of the file is streamed; the table is 3 MB). Without the table, the risk
is `1 − confidence`; the header of the page says which is in use.

The detector was trained on words decoded with the 3-gram language model, while this app decodes
with ClearScribe's own beam search without a language model, so its probabilities are a guide
rather than calibrated.

### LLM correction (optional)

When an LLM is configured, the **Ask the LLM** option sends the transcript of each segment with the
flagged words marked, each flagged word's replacement options and the glossary (never the audio,
and never asks about confident words or words you already changed). The LLM may keep a flagged
word or replace it with one of its options or a glossary term; a word from outside those lists
only when the context clearly needs it. Every answer is checked: only flagged words can change.
In *written in* mode, replacements by glossary terms are applied at once (purple, can be undone);
all others wait in the Review list as purple suggestions.

| Variable | Meaning |
|---|---|
| `LLM_PROVIDER` | `anthropic`, `openrouter` or `none`; without it, Anthropic is used when `ANTHROPIC_API_KEY` is set, else OpenRouter when `OPENROUTER_API_KEY` is set |
| `ANTHROPIC_API_KEY` | key for Claude (needs `pip install anthropic`); model `claude-opus-5-5` by default |
| `OPENROUTER_API_KEY` | key for OpenRouter; model `google/gemma-4-31b-it:free`, fallback `nvidia/nemotron-3.5-lightning:free` |
| `LLM_MODEL`, `LLM_FALLBACK` | other models |
| `CLEARSCRIBE_APP_ENV_FILE` | a `KEY=VALUE` file to read these from (real environment variables win) |

With Claude, a request the safety classifiers decline is re-run on a fallback model in the same
call (server-side fallback); a busy free OpenRouter model is retried once, then its fallback is
tried. When a key reaches its rate limit, LLM correction pauses until the server restarts.

Not ported from the Group 9 app: decoding with the KenLM 3-gram language model (pyctcdecode), and
the beam search's n-best lists as LLM alternatives. ClearScribe's decoder and replacement options
are used instead.

## Run locally

From the repository root:

```bash
pip install -r requirements.txt
python -m clearscribe_app.download_models    # once; afterwards everything runs offline
python -m clearscribe_app.app                # http://127.0.0.1:5001
```

Docker (also what the Hugging Face Space runs):

```bash
docker build -f clearscribe_app/Dockerfile -t clearscribe-app .
docker run -p 7860:7860 clearscribe-app
```

Hugging Face Space (free ZeroGPU hardware, Gradio SDK): upload `app.py`, `requirements.txt` and
`README.md` from `clearscribe_app/space/` to the root of a Space. `app.py` downloads a pinned commit of
this repository and serves the app; every model runs on the CPU (`CLEARSCRIBE_APP_DEVICE=cpu`).
On CPU hardware, the Docker build above works too.

Settings (environment variables, see `clearscribe_app/config.py`): `CLEARSCRIBE_APP_ASR_MODEL`,
`CLEARSCRIBE_APP_LANGUAGES` (e.g. `hi,fr`), `CLEARSCRIBE_APP_DEFAULT_LANGUAGE`,
`CLEARSCRIBE_APP_GLOSSARY_INTEGRATE` (0.6), `CLEARSCRIBE_APP_GLOSSARY_SUGGEST` (0.4),
`CLEARSCRIBE_APP_FLAG_THRESHOLD` (0.5, the slider's starting point), `CLEARSCRIBE_APP_MAX_UPLOAD_MB`
(50), `CLEARSCRIBE_APP_DATA_DIR` (where the unigram table is kept, `~/.cache/clearscribe`),
`CLEARSCRIBE_APP_UNIGRAMS` (the table's path), and the LLM variables above.

## Translation of glossary names

OPUS-MT models garble names they have never seen. Glossary words are swapped for numeric
placeholders (101, 202, …) before translation and put back afterwards. If a model drops or alters
a placeholder, that sentence is translated again with a second set (1001, 2002, …); placeholders
written in Devanagari digits are recognised, and letters the model glues onto a placeholder are
removed. If a name is lost both times, it is appended in brackets, so it is never lost. Marathi and Urdu OPUS-MT models were tried and left out
because they dropped whole sentences.

## Models and licences

| Use | Model | Licence |
|---|---|---|
| Speech recognition | kumargulshan/wav2vec2-base-ls960-noise-robust | see model card |
| Word-error detector | Group 9 HistGradientBoosting model; unigrams of the OpenSLR 11 LibriSpeech 3-gram LM | MIT (Group 9 project); LM: public domain (openslr.org/11) |
| Translation | Helsinki-NLP/opus-mt-en-{hi,fr,de,es} | CC-BY 4.0 |

The example recordings in `static/examples/` are from LibriSpeech test-clean (CC BY 4.0); the
noisy one has white noise added at 5 dB SNR.

## Layout

```
clearscribe_app/
  config.py            settings and model IDs
  align.py             CTC forced alignment and path scores
  speech.py            loads the speech model
  review.py            flags, alternatives, prediction-based glossary integration, modes, parts
  spotting.py          aggressive spotting: spelling variants, acronyms, run-together words
  risk.py              word-error detector (numpy) and its unigram table
  live.py              live microphone sessions: segmentation and incremental transcription
  llm.py               optional LLM correction (Claude or OpenRouter)
  translate.py         OPUS-MT translation with glossary-name protection
  app.py               Flask routes
  download_models.py   pre-download every model and the unigram table
  assets/              the word-error detector
  tools/               export_detector.py (scikit-learn model -> assets/error_detector.npz)
  templates/, static/  page, recorder, UI and example recordings
tests/test_clearscribe_app.py, tests/test_clearscribe_app_features.py
```

## HTTP API

| Method and path | Purpose |
|---|---|
| `GET /` | the web page |
| `GET /api/config` | speech model, languages, limits, flag threshold, risk model, LLM status, examples |
| `POST /api/transcribe` | form fields `audio` (file), `glossary` (text), `mode` (`apply` or `suggest`) and `aggressive` (`1`); returns words with timings, confidences, error risk, flags, alternatives, glossary matches (with parts), term status, the boosted decode and timings |
| `POST /api/live` | form fields `glossary`, `mode`, `aggressive`; opens a live session and returns its (empty) result with `live.id` |
| `POST /api/live/<id>/audio` | body: raw 16-bit little-endian mono PCM at 16 kHz (at most 30 s); `?final=1` transcribes the rest and ends the session. Returns the transcript so far (same fields as `/api/transcribe`) and `live.partial`, the preview of words not yet in a segment |
| `DELETE /api/live/<id>` | ends a live session without transcribing the rest |
| `POST /api/llm` | JSON `{"words": [{"text", "risk", "alternatives", "locked"}], "segments": [{"first", "last"}], "glossary": [...], "threshold": 0.5}`; returns `{"fixes": [{"i", "old", "new", "source"}], "asked", "status"}` |
| `POST /api/translate` | JSON `{"texts": [...], "lang": "hi", "keep": [glossary words]}`; returns `{"translations": [...]}` |

## Tests

`tests/test_clearscribe_app.py` and `tests/test_clearscribe_app_features.py` (run with
`python -m pytest` from the repository root) cover forced alignment, glossary prediction and
integration, apply/suggest modes, aggressive spotting, word-wise parts, flagged-word alternatives,
the word-error detector (against the original model's outputs), live sessions, LLM prompt and reply
checking, the HTTP routes and glossary-name protection in translation. They use stub models, so no
download or API key is needed.
