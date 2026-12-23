---
title: ClearScribe
emoji: 🎧
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 6.32.0
python_version: '3.12'
app_file: app.py
pinned: false
short_description: Noise-robust English transcription with glossary prediction
models:
  - kumargulshan/wav2vec2-base-ls960-noise-robust
  - Helsinki-NLP/opus-mt-en-hi
  - Helsinki-NLP/opus-mt-en-fr
  - Helsinki-NLP/opus-mt-en-de
  - Helsinki-NLP/opus-mt-en-es
datasets:
  - ChemYukti/g9-assets
---

# ClearScribe

Built on the noise-robust English model
[`kumargulshan/wav2vec2-base-ls960-noise-robust`](https://huggingface.co/kumargulshan/wav2vec2-base-ls960-noise-robust).

Add up to 20 glossary words, then speak (the transcript grows while you talk) or upload English
speech. Glossary words are written into the transcript (or only suggested) where the model's
prediction supports them; a word-error detector flags words that may be wrong, each with replay,
alternative readings and your own wording; an optional LLM suggests fixes for flagged words.
Export `.txt` / `.srt` / `.json`, with an optional Hindi, French, German or Spanish translation.

- **Noise Lab** (`/noise-lab`): record or pick speech, mix in the Group 9 project's own noise
  (training noise: white, pink, MUSAN noise and music; never seen in training: brown and 50 ESC-50
  everyday sounds; rooms and a phone line), hear clean / noise / mix, compare the clean and noisy
  transcripts, and send the noisy mix to ClearScribe to transcribe.
- **Project journey** and **Audio demo** pages; Help, and a light / dark switch.

The noise sounds and the audio demo come from the dataset
[`ChemYukti/g9-assets`](https://huggingface.co/datasets/ChemYukti/g9-assets): MUSAN (CC BY 4.0),
ESC-50 (CC BY-NC 3.0, non-commercial), OpenSLR 28 room impulse responses (Apache 2.0), LibriSpeech
(CC BY 4.0).

LLM correction is off unless a key is set in the Space's secrets: `OPENROUTER_API_KEY`, or
`ANTHROPIC_API_KEY` (add `anthropic` to `requirements.txt`). Only text is sent, never audio.

Source code and documentation: https://github.com/chemyukti/clearscribe (`clearscribe_app/`).
`app.py` here downloads a pinned commit of that repository and serves it. This Space runs on
ZeroGPU hardware, but ClearScribe's models run on the CPU.
