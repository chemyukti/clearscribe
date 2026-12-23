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

The page has the layout of the Group 9 Gradio app: settings and audio on the left; the highlighted
transcript, Replay, the correction row and the review queue on the right (nothing is ever inserted
between the transcript, Replay and the correction row); the final transcript and export below. Its
colours are the Group 9 design tokens (Catppuccin Latte, and Frappé in dark mode) with a gradient
header. **? Help** opens a short guide and the colour key; the **◐ Auto / ☀ Light / ☾ Dark** button
picks the theme (saved in the browser as `g9_theme`, shared with the Noise Lab and the journey).

The header links to three pages that open in a new tab: the **Noise Lab** (below), the **Project journey**
(`static/journey/`, twelve steps from the problem to the reproducible live demo, with interactive
charts, a Clean / Detailed switch and light / dark themes) and the **Audio demo**
(`/audio-demo/`, shown when the assets dataset is there: what each noise and SNR sounds like, the effects and combinations, a mixer
that downloads a WAV to upload here, and 36 ready-made noisy versions of two LibriSpeech test
recordings with their reference text and glossary).

**Clean view** (the switch at the top right, on by default and remembered by the browser) keeps
only what is needed to transcribe and review: the glossary, its mode, translation, the audio, the
transcript with a short colour key, the correction box, the review queue and the export. It hides the
long explanations, the full colour legend, aggressive spotting, the LLM option, the flag-sensitivity
slider and the glossary details. Switch it off to see every option.

**Noise Lab** (`/noise-lab`, its own page, one column):
1. *Your speech*: record (at most 60 s), use one of the examples, or upload a file.
2. *Add noise*: preset chips, one noise (green = **used in training**: white, pink, MUSAN noise,
   MUSAN music; peach = **never seen in training**: brown, the 50 ESC-50 everyday sounds, chosen in a
   second list) and its SNR (−5 to 20 dB, default 5). *More options*: a second noise and its SNR, a
   room (simulated = training, real measured = test only), a phone line (8 kHz band) and the seed.
   **Mix** mixes it on the server exactly as on the Group 9 test grid (`g9noise/`, the project's
   `noise.py` and noise mixer, unchanged).
3. *Listen and use it*: the measured SNR, the condition, players for **Clean**, **Noise only** and
   **Mix**, then **Transcribe this mix →** (opens ClearScribe with the mix in Upload), **Download
   mix (WAV)**, and **Compare clean vs noisy transcript** (the words the noise changed, and the share
   of words changed).

The server can also mix noise into a live recording (`noise` field of `/api/live`,
`/api/live/<id>/noise`); the main page no longer uses it.

1. **Glossary (optional, up to 20 words).** Before recording or uploading, list names, places or
   terms you expect to hear, one per line. The line under the box lists the terms ready (× removes one).
   * **Glossary mode.** *Apply*: glossary words the audio clearly supports go straight into the
     transcript (each can be undone). *Suggest only*: every glossary word waits for review.
   * **Aggressive name spotting** also tries spelling variants (Shivaji / Sivaji, Kumar / Koomar),
     acronyms spoken as letters (IIT as "I I T") and a term run together with the next or previous
     word ("sivajipark" → "Shivaji park").
   * **LLM correction of flagged words** (switched off, with the reason, when no LLM is configured;
     see below). Ticking it after a transcript is made asks the LLM at once.
   * **Flag sensitivity (risk threshold)**, 0.1–0.9: the error risk at which words are highlighted
     (and sent to the LLM).
   * **Translate the final transcript** (unticked on every visit): when ticked, choose Hindi, French,
     German or Spanish; only then is the translation requested and shown under the final transcript.
2. **Audio.**
   * **🎙 Live**: press **● Record**; the transcript grows while you speak. The browser sends the
     audio every second; the server cuts it into 6–15 s segments at pauses between words (from the
     model's own word timings, or the loudness as a fallback) and runs each segment through the full
     pipeline, with 4 s of audio before and 1 s after it as context. The words not yet in a segment
     are shown grey ("listening…").
   * **📁 Upload** a file (wav, flac, ogg, mp3, up to 50 MB) and press **Transcribe**, or click one
     of the two **examples** (LibriSpeech test-clean, clean and with white noise at 5 dB; an empty
     glossary is filled with "Lady Vavasour, Talmash"). A mix sent from the Noise Lab
     (`/?mix=<id>`) arrives here as the chosen file, with a chip naming its noise and SNR (✕ removes
     it); press Transcribe as usual. After 30 minutes the mix has expired and the chip says so.
   * A stats line shows the audio length, words, flagged words, glossary terms in the transcript
     and to review, LLM fixes, edits, segments and the real-time factor.
3. **Transcript (working copy).** One line per segment (its time replays the sentence), with
   highlights: *likely wrong* (red, risk ≥ 70 % and the threshold), *check* (amber), *edited*,
   *glossary applied* (green), *glossary suggestion* (blue), *glossary term* (heard as it is),
   *LLM fix* and *LLM suggestion* (purple), and deleted words struck through.
4. **Correct.** Click a word to replay it (±1 s) and select it: the line under the transcript shows
   its risk and confidence, the box below holds the word, with the model's other readings,
   look-alike glossary words and the LLM's suggestion as buttons. **Replace** (or Enter) writes the
   box into the transcript, **Delete** removes the word, **Revert / undo** goes back to what was
   heard. Clicking a glossary term selects the whole term.
5. **Review queue.** One row per glossary change, LLM suggestion, flagged word and edit, with its
   time, what was heard, the suggestion, the model prediction or error risk, and its status. A term
   that changes several heard words (GOSHEN COME → Gulshan Kumar) has a *whole term* row and a
   *└ word* row per word. Click a row to replay and select it, then **✔ Accept selected** or
   **✘ Reject selected**.
6. **Final transcript** (and its translation) and **Export TXT / SRT / JSON (+ recording)**: the
   downloads are the transcript as `.txt` and `.srt` (with the translation under each sentence),
   `.json` (every word with its timing, risk, edit and LLM fix, the glossary decisions and
   timings), `transcript_standard_no_glossary.txt` (the standard decode, when there is a glossary)
   and the recording (WAV for live recordings). They follow later edits. A fold-out shows the status
   of each glossary term and the glossary-boosted decode for comparison.
7. **🗑 Delete recording** clears the audio, transcript and review so you can start again. Audio is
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

When an LLM is configured, the **LLM correction** option sends the transcript of each segment with the
flagged words marked, each flagged word's replacement options and the glossary (never the audio,
and never asks about confident words or words you already changed). The LLM may keep a flagged
word or replace it with one of its options or a glossary term; a word from outside those lists
only when the context clearly needs it. Every answer is checked: only flagged words can change.
In *written in* mode, replacements by glossary terms are applied at once (purple, can be undone);
all others wait in the review queue as purple suggestions.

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

Added noise and the audio demo: MUSAN noise and music (Snyder, Chen and Povey, 2015; CC BY 4.0),
ESC-50 (Piczak, 2015; CC BY-NC 3.0, so non-commercial use only), room impulse responses from
OpenSLR 28 (Ko et al., 2017; Apache 2.0), synthetic white / pink / brown noise, speech from
LibriSpeech (Panayotov et al., 2015; CC BY 4.0). The attribution is also shown on the Noise Lab
page; `g9noise/LICENSES.md` has the full text.

The noise banks (101 MB) and the audio demo (74 MB) are kept out of this repository, in the Hugging
Face dataset `ChemYukti/g9-assets` (`noise_pack/` and `audio_demo/` at its top level, as in the Group 9
handover's `g9noise/noise_pack/` and `audio_demo/`). `python -m clearscribe_app.download_models` (run
by the Dockerfile and the Space) downloads it into the Hugging Face cache; the app then reads it from
the cache without the network. A private dataset needs a read token in `HF_TOKEN`. Other sources, used
first: `G9_NOISE_DIR` (a noise_pack folder), a local `g9noise/noise_pack/` or `static/audio_demo/`.
`G9_ASSETS_REPO` names another dataset, or turns the download off when empty. Without the banks only
white, pink and brown noise are offered, and the Audio demo link is hidden.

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
  noise.py             added noise: settings, upload and live mixing, the "what the model heard" store
  g9noise/             the Group 9 noise functions and mixer, and the noise banks (noise_pack/)
  app.py               Flask routes
  download_models.py   pre-download every model and the unigram table
  assets/              the word-error detector
  tools/               export_detector.py (scikit-learn model -> assets/error_detector.npz)
  templates/, static/  page, recorder, UI and example recordings
  static/journey/      the Project journey page
tests/test_clearscribe_app.py, tests/test_clearscribe_app_features.py, tests/test_clearscribe_app_noise.py
```

## HTTP API

| Method and path | Purpose |
|---|---|
| `GET /` | the web page |
| `GET /api/config` | speech model, languages, limits, flag threshold, risk model, LLM status, examples |
| `POST /api/transcribe` | form fields `audio` (file), `glossary` (text), `mode` (`apply` or `suggest`), `aggressive` (`1`) and optionally `noise` (JSON `{"noise1", "esc1", "snr1", "noise2", "esc2", "snr2", "room", "phone", "seed"}`, which adds `heard`); returns words with timings, confidences, error risk, flags, alternatives, glossary matches (with parts), term status, the boosted decode and timings |
| `POST /api/live` | form fields `glossary`, `mode`, `aggressive`, `noise`; opens a live session and returns its (empty) result with `live.id` |
| `POST /api/live/<id>/audio` | body: raw 16-bit little-endian mono PCM at 16 kHz (at most 30 s); `?final=1` transcribes the rest and ends the session. Returns the transcript so far (same fields as `/api/transcribe`) and `live.partial`, the preview of words not yet in a segment |
| `POST /api/live/<id>/noise` | JSON `{"noise": {...}}` (or `{"noise": {"on": false}}`): the noise mixed into the live recording from now on |
| `GET /noise-lab` | the Noise Lab page |
| `POST /api/noise/mix` | form fields `audio` (at most 60 s) and `noise` (JSON, as for `/api/transcribe`); mixes without transcribing and returns `{"heard": {...}}` |
| `GET /api/heard/<id>/info` | the condition, SNR and audio links of a stored mix |
| `GET /api/noise/options` | the noises (with `role` training / test only), rooms, ESC-50 sounds and presets |
| `GET /api/heard/<id>/<clean\|noise\|mix>.wav` | the audio of a transcript made with added noise (kept 30 minutes) |
| `POST /api/heard/<id>/compare` | transcribes the clean and the noisy version; returns both texts and the word diff |
| `DELETE /api/live/<id>` | ends a live session without transcribing the rest |
| `POST /api/llm` | JSON `{"words": [{"text", "risk", "alternatives", "locked"}], "segments": [{"first", "last"}], "glossary": [...], "threshold": 0.5}`; returns `{"fixes": [{"i", "old", "new", "source"}], "asked", "status"}` |
| `POST /api/translate` | JSON `{"texts": [...], "lang": "hi", "keep": [glossary words]}`; returns `{"translations": [...]}` |

## Tests

`tests/test_clearscribe_app.py`, `tests/test_clearscribe_app_features.py` and
`tests/test_clearscribe_app_noise.py` (run with
`python -m pytest` from the repository root) cover forced alignment, glossary prediction and
integration, apply/suggest modes, aggressive spotting, word-wise parts, flagged-word alternatives,
the word-error detector (against the original model's outputs), live sessions, LLM prompt and reply
checking, the HTTP routes and glossary-name protection in translation. They use stub models, so no
download or API key is needed.
