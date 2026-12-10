"use strict";

// Microphone capture as 16 kHz mono 16-bit audio: a WAV at the end, and pieces while recording
// (for live transcription), which the server reads without any extra codec.
class Recorder {
  static TARGET_RATE = 16000;

  constructor() {
    this.chunks = [];
    this.length = 0;
    this.rate = Recorder.TARGET_RATE;
    this.ctx = null;
    this.fresh = [];            // chunks not yet handed out by take()
    this.rest = new Float32Array(0);
    this.phase = 0;             // fractional source position carried between take() calls
  }

  async start() {
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: false, autoGainControl: true },
    });
    this.ctx = new (window.AudioContext || window.webkitAudioContext)();
    this.rate = this.ctx.sampleRate;
    this.source = this.ctx.createMediaStreamSource(this.stream);
    // ScriptProcessorNode is deprecated but works in every browser without a separate worklet file.
    this.node = this.ctx.createScriptProcessor(4096, 1, 1);
    this.node.onaudioprocess = (e) => {
      const data = new Float32Array(e.inputBuffer.getChannelData(0));
      this.chunks.push(data);
      this.fresh.push(data);
      this.length += data.length;
      if (this.onlevel) {
        let sum = 0;
        for (let i = 0; i < data.length; i += 16) sum += data[i] * data[i];
        this.onlevel(Math.min(1, Math.sqrt(sum / (data.length / 16)) * 6));
      }
    };
    this.source.connect(this.node);
    this.node.connect(this.ctx.destination);
    this.startedAt = performance.now();
  }

  get seconds() { return this.length / this.rate; }

  async stop() {
    if (!this.ctx) return;
    this.node.disconnect();
    this.source.disconnect();
    this.stream.getTracks().forEach((t) => t.stop());
    await this.ctx.close();
    this.ctx = null;
  }

  // The audio recorded since the last call, at 16 kHz, as 16-bit little-endian PCM (an ArrayBuffer).
  take() {
    const ratio = this.rate / Recorder.TARGET_RATE;
    const total = this.rest.length + this.fresh.reduce((n, c) => n + c.length, 0);
    const src = new Float32Array(total);
    src.set(this.rest, 0);
    let offset = this.rest.length;
    for (const c of this.fresh) { src.set(c, offset); offset += c.length; }
    this.fresh = [];
    const n = Math.max(0, Math.floor((total - this.phase) / ratio));
    const out = new DataView(new ArrayBuffer(n * 2));
    for (let i = 0; i < n; i++) {
      const a = Math.floor(this.phase + i * ratio), b = Math.min(total, Math.floor(this.phase + (i + 1) * ratio));
      let sum = 0;
      for (let j = a; j < b; j++) sum += src[j];
      const x = Math.max(-1, Math.min(1, sum / Math.max(1, b - a)));
      out.setInt16(i * 2, x < 0 ? x * 0x8000 : x * 0x7fff, true);
    }
    const used = this.phase + n * ratio;
    const whole = Math.floor(used);
    this.phase = used - whole;
    this.rest = src.slice(whole);
    return out.buffer;
  }

  // Everything recorded so far, as a WAV Blob.
  wav() {
    const all = new Float32Array(this.length);
    let offset = 0;
    for (const c of this.chunks) { all.set(c, offset); offset += c.length; }
    return encodeWav(downsample(all, this.rate, Recorder.TARGET_RATE), Recorder.TARGET_RATE);
  }
}

function downsample(samples, from, to) {
  if (from === to) return samples;
  const ratio = from / to;
  const out = new Float32Array(Math.floor(samples.length / ratio));
  for (let i = 0; i < out.length; i++) {
    // average the source samples that fall in this output sample (simple anti-aliasing)
    const a = Math.floor(i * ratio), b = Math.min(samples.length, Math.floor((i + 1) * ratio));
    let sum = 0;
    for (let j = a; j < b; j++) sum += samples[j];
    out[i] = sum / Math.max(1, b - a);
  }
  return out;
}

function encodeWav(samples, rate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const v = new DataView(buffer);
  const text = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  text(0, "RIFF"); v.setUint32(4, 36 + samples.length * 2, true); text(8, "WAVE");
  text(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  text(36, "data"); v.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}
