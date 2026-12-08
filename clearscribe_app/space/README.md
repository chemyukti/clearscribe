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
  - facebook/mms-tts-eng
  - Helsinki-NLP/opus-mt-en-hi
  - Helsinki-NLP/opus-mt-en-fr
  - Helsinki-NLP/opus-mt-en-de
  - Helsinki-NLP/opus-mt-en-es
---

# ClearScribe (Record + Learning modes)

Built on the noise-robust English model
[`kumargulshan/wav2vec2-base-ls960-noise-robust`](https://huggingface.co/kumargulshan/wav2vec2-base-ls960-noise-robust).

- **Record mode**: add up to 20 glossary words, then record or upload English speech. Glossary
  words are written into the transcript where the model's prediction supports them; unsure words
  are flagged with replay, alternative readings and your own wording. Export `.txt` / `.srt`, with
  an optional Hindi, French, German or Spanish translation.
- **Learning mode**: practise English sentences, hear them spoken, read them aloud and get a
  per-word pronunciation score.

Source code and documentation: https://github.com/chemyukti/clearscribe (`clearscribe_app/`).
`app.py` here downloads a pinned commit of that repository and serves it. This Space runs on
ZeroGPU hardware, but ClearScribe's models run on the CPU.

The tutor's voice (facebook/mms-tts-eng) is licensed CC-BY-NC 4.0 (non-commercial use).
