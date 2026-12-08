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
  - facebook/mms-tts-eng
  - Helsinki-NLP/opus-mt-en-hi
  - Helsinki-NLP/opus-mt-en-fr
  - Helsinki-NLP/opus-mt-en-de
  - Helsinki-NLP/opus-mt-en-es
---

# ClearScribe: Record and Learning app

Built on the noise-robust English model
[`kumargulshan/wav2vec2-base-ls960-noise-robust`](https://huggingface.co/kumargulshan/wav2vec2-base-ls960-noise-robust).

## Record mode

1. **Glossary (optional, up to 20 words).** Before recording or uploading, list names, places or
   terms you expect to hear, one per line. Each word is shown as a chip; its × removes it.
2. **Record or upload** (wav, flac, ogg, mp3, up to 50 MB).
3. **Review.** The transcript comes back with:
   * **Glossary words written in by prediction** (green). See below.
   * **Glossary words to review** (amber): the audio partly supports them, so they stay as heard
     until you choose.
   * **Flagged words** (dotted): words the model was unsure of. Each has ▶ replay (±1 s around
     the word), the model's other readings and look-alike glossary words, each with its predicted
     likelihood, and a box to type your own wording.
4. **Edit any word.** Click a word in the transcript to replay it, type a new wording or
   **delete** it. Flagged words and glossary words in the Review list have a delete button too.
   Deleted words are shown struck through, can be restored, and are left out of the downloads.
5. **Download** the reviewed transcript as `.txt` or `.srt`, with an optional translation (Hindi,
   French, German or Spanish) next to each sentence.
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

## Learning mode

Pick a practice sentence (Beginner / Intermediate / Advanced) or type your own, press 🔊 Listen
(English voice, MMS-TTS), then **Read it aloud**. ClearScribe scores each word as correct, unclear,
close, wrong or missed, gives a 0–100 score with feedback, and lets you replay how you said each
word or hear how it should sound. The sentence's meaning is shown in the chosen language.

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
`CLEARSCRIBE_APP_LOW_CONFIDENCE` (0.5), `CLEARSCRIBE_APP_MAX_UPLOAD_MB` (50).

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
| Tutor voice | facebook/mms-tts-eng | CC-BY-NC 4.0 (non-commercial) |
| Translation | Helsinki-NLP/opus-mt-en-{hi,fr,de,es} | CC-BY 4.0 |

## Layout

```
clearscribe_app/
  config.py            settings and model IDs
  align.py             CTC forced alignment and path scores
  speech.py            recognition (ClearScribe scorer + beam search, then alignment)
  review.py            Record mode: flags, alternatives, prediction-based glossary integration
  translate.py         OPUS-MT translation with glossary-name protection
  tts.py               English voice for the tutor
  tutor.py             practice sentences and pronunciation scoring
  app.py               Flask routes
  download_models.py   pre-download every model
  templates/, static/  page, recorder and UI
tests/test_clearscribe_app.py
```

## HTTP API

| Method and path | Purpose |
|---|---|
| `GET /` | the web page |
| `GET /api/config` | speech model, languages, limits, practice sentences |
| `POST /api/transcribe` | form fields `audio` (file) and `glossary` (text); returns words with timings, confidences, flags, alternatives and glossary matches |
| `POST /api/translate` | JSON `{"texts": [...], "lang": "hi", "keep": [glossary words]}`; returns `{"translations": [...]}` |
| `POST /api/speak` | JSON `{"text": "..."}` (one sentence, up to 300 characters); returns `{"url": ...}` for an English voice clip |
| `GET /api/clips/<id>.wav` | the voice clip (the most recent clips are kept in memory) |
| `POST /api/practice` | form fields `audio`, `target` (the sentence) and optional `lang`; returns per-word pronunciation results, a 0–100 score and the sentence's meaning |

## Tests

`tests/test_clearscribe_app.py` (run with `python -m pytest` from the repository root) covers
forced alignment, glossary prediction and integration, flagged-word alternatives, the HTTP routes,
pronunciation scoring and glossary-name protection in translation. It uses a stub speech model, so
no download is needed.
