---
title: ClearScribe
emoji: 🎙️
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
short_description: Glossary-assisted review for noisy interview transcripts
---

# ClearScribe

ClearScribe is a noise-robust English speech-to-text project. It has two web apps that share one
wav2vec 2.0 CTC scorer and one glossary-aware CTC beam-search decoder (`clearscribe/`):

| | Glossary review app | transcription app |
|---|---|---|
| Folder | `app.py`, `clearscribe/`, `templates/`, `static/` | `clearscribe_app/` |
| Speech model | `facebook/wav2vec2-base-960h` (or your own finetuned model) | [`kumargulshan/wav2vec2-base-ls960-noise-robust`](https://huggingface.co/kumargulshan/wav2vec2-base-ls960-noise-robust) |
| What it does | Upload an interview, decode it with and without a glossary, accept or reject each glossary suggestion | Live or uploaded recordings; glossary words integrated by the model's prediction (or only suggested), aggressive spotting, word-error detector flags, optional LLM correction, review with replay, replace and delete, translated `.txt`/`.srt`/`.json` export |
| Run | `python app.py` → http://127.0.0.1:5000 | `python -m clearscribe_app.app` → http://127.0.0.1:5001 |
| Details | this file | [clearscribe_app/README.md](clearscribe_app/README.md) |

**Live demo** of the transcription app: https://huggingface.co/spaces/ChemYukti/clearscribe

### Quick start (both apps)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest                                        # no model download needed

python app.py                                           # Glossary review app, port 5000
python -m clearscribe_app.download_models               # once: speech and translation models
python -m clearscribe_app.app                           # transcription app, port 5001
```

Tested with Python 3.12 and 3.13. Everything runs on a CPU; a GPU is used automatically when one is present.

### Repository layout

```
app.py                     Glossary review app: Flask routes
clearscribe/               shared core: audio loading, wav2vec 2.0 scoring, CTC beam search with
                           glossary boost, review queue, evaluation script
templates/, static/        Glossary review app page and frontend
clearscribe_app/           transcription app (see its README)
  space/                   files for the Hugging Face Space (ZeroGPU, Gradio SDK)
  Dockerfile               container for CPU hosting
tests/                     pytest suite for both apps
Dockerfile                 container for the Glossary review app
requirements.txt           dependencies for both apps
```

## Glossary review app

Before uploading a recording, the interviewer can list up to 20 names, places or short phrases
they expect to hear (for example the speaker's name or the street where the interview took place).
ClearScribe scores the audio once with the existing wav2vec 2.0 CTC model, then decodes it twice:

1. **Standard**: CTC prefix beam search with no glossary.
2. **Glossary-assisted**: the same beam search with a small boost for glossary terms.

Where the glossary-assisted transcript contains a glossary term and the standard transcript says
something else, the change goes to a **review queue** with timestamps. The reviewer replays that
part of the audio (±1 s around the words) and accepts or rejects it. Nothing in the transcript
changes until a suggestion is accepted. Glossary terms that never appear are reported as
*not heard* and stay out of the transcript.

Example: a noisy clip says "We met near Neeladri Road", and the glossary is `Neeladri Road`, `Aniruddha`.

| | |
|---|---|
| Standard | we met near **neela road** |
| Suggestion (pending review) | neela road → **Neeladri Road**, 0:03.2–0:04.1, ▶ replay |
| Glossary status | Neeladri Road: suggested · Aniruddha: not heard |

### Run the app

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000. The first transcription downloads and loads the model.

By default the app uses the public `facebook/wav2vec2-base-960h` checkpoint. To use the
noise-robust finetuned model, point `CLEARSCRIBE_MODEL` at its saved directory (the training
notebook writes it to `wav2vec2_librispeech/final_model`):

```bash
CLEARSCRIBE_MODEL=/path/to/wav2vec2_librispeech/final_model python app.py
```

Other settings (environment variables, see `clearscribe/config.py`):

| Variable | Default | Meaning |
|---|---|---|
| `CLEARSCRIBE_GLOSSARY_BOOST` | `1.5` | Default boost per matched character (the UI slider overrides it per upload, 0–5) |
| `CLEARSCRIBE_BEAM_WIDTH` | `16` | Beam width for both decodes |
| `CLEARSCRIBE_LOW_CONFIDENCE` | `0.5` | Words below this confidence get a dotted underline |
| `CLEARSCRIBE_CHUNK_SECONDS` | `20` | Long audio is scored in windows of this length, with 2 s of context on each side |
| `CLEARSCRIBE_UPLOAD_DIR` | system temp dir | Where uploaded audio is kept while the server runs |

### How the glossary boost works

`clearscribe/decoder.py` is a character-level CTC prefix beam search. Glossary terms are stored in a
character trie, and multi-word terms keep the word delimiter between their words. While a
hypothesis spells a term from a word boundary, each matching character adds `boost` to its
score. That bonus is **provisional**:

* If the hypothesis leaves the term mid-way ("NEELA" then a space), the bonus is withdrawn.
* The term only keeps its bonus when it is complete and followed by a word boundary (or the end of the audio).
* A term cannot start or end inside another word.

So the decoder is rewarded for spelling a whole glossary term, never for words that only start
like one. A term the speaker never said would need its characters to be emitted against the
acoustic evidence, which a small boost cannot outweigh. Both decodes use the same frame
log-probabilities, so every difference between them comes from the glossary.

Word timestamps come from the CTC frame where each character is emitted (20 ms per frame). Word
confidence is the minimum posterior of the word's characters at those frames, the same signal
used for word-level error flags. A word forced in by the glossary against weak evidence therefore
shows low confidence.

### Evaluate glossary off vs. on

Run the same held-out noisy clips with the glossary off and on:

```bash
python -m clearscribe.evaluate manifest.csv --out results/glossary_eval
```

`manifest.csv` needs `audio_path` and `text` columns. `audio_path` can point to wav/flac/ogg/mp3 or
to the `.pt` waveform tensors from the dataset pipeline. An optional `glossary` column holds terms
separated by `;`, and optional `noise_type`/`snr_db` columns break the results down by condition.
LibriSpeech has no glossaries, so `--auto-glossary` builds one per utterance: rare words from its
own reference (spoken terms) plus rare words from other utterances (unspoken terms). The choice
depends only on the reference text, so every noise condition of an utterance gets the same glossary.

Reported for glossary **off** and **on** (*on* means every suggestion accepted):

* **spoken_term_accuracy**: share of spoken glossary-term occurrences transcribed correctly
* **unspoken_term_rate**: share of (clip, unspoken term) pairs where the term appears in the output
* **wer**: word error rate

Results are written to `summary.json` (overall and per noise condition) and `per_clip.csv`.

### Tests

```bash
python -m pytest
```

The tests for both apps use synthetic CTC posteriors in the model's vocabulary layout and a stub model, so they
run without downloading the network.

### Layout (Glossary review app)

```
app.py                    Flask routes (upload, job, audio, review, export)
clearscribe/
  config.py               settings
  audio.py                load any audio file or .pt tensor as 16 kHz mono
  asr.py                  wav2vec 2.0 scoring, chunked for long recordings
  decoder.py              CTC prefix beam search + glossary boost, word timings and confidence
  glossary.py             glossary parsing, transcript comparison, review queue
  pipeline.py             score once, decode twice, build suggestions
  evaluate.py             glossary off/on evaluation
templates/index.html      page
static/app.js, style.css  frontend
tests/                    pytest suite
```

### Scope

No model retraining, speaker identification or multilingual support. The glossary applies to one
upload only and is not stored across recordings.

## transcription app

Full documentation: [clearscribe_app/README.md](clearscribe_app/README.md). In short:

* **The page** has the layout of the Group 9 Gradio app: settings and audio on the left, the
  highlighted transcript with replay and correction on the right, the review queue, final
  transcript and export below.
* **Live or uploaded audio.** With **🎙 Live** the transcript grows while you speak (6–15 s
  segments cut at pauses); a file can be uploaded instead, or one of two example recordings tried.
* **Glossary (up to 20 words)** entered before recording or uploading. Each glossary word is listed
  with × to remove it. Glossary words are either written in or only suggested, and
  aggressive spotting also finds spelling variants, acronyms and words run together.
* **Prediction-based integration.** For every stretch of the transcript that resembles a glossary
  word, the speech model scores the glossary spelling against what was heard on the same audio
  frames. Strong predictions are written into the transcript, weaker ones are left for review.
* **Review.** A word-error detector gives every word an error risk; risky words are flagged (red:
  likely wrong, amber: check) at a sensitivity set with a slider. Each can be replayed (±1 s), replaced by
  one of the model's other readings, a look-alike glossary word or the user's own text, or deleted.
  Any transcript word can be clicked to replay, change or delete it, and every change can be undone.
  **Delete recording** clears the audio, transcript and review.
  A multi-word glossary change is reviewed word by word or as a whole term.
* **Optional LLM correction** (Claude or OpenRouter): the flagged words, their options and the
  glossary are sent (never audio); suggestions are shown in purple and can be undone.
* **Export** `.txt`, `.srt` or `.json` and the recording, with an optional Hindi, French, German or
  Spanish translation that keeps glossary names unchanged.

Audio is processed in memory and never stored on the server.
