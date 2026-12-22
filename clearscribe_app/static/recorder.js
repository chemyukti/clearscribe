"use strict";

// Background noise mixed into the microphone signal, to hear how the model copes with noise.
// "manual": one noise type at a chosen SNR; "auto": a random type and SNR (0-20 dB, the range the
// model was trained on) every few seconds. The noise is part of the recording and of what is transcribed.
class NoiseMixer {
  static TYPES = {
    white: "white noise (hiss)",
    pink: "pink noise (rain, fan)",
    brown: "brown noise (rumble, traffic)",
    hum: "electric hum (50 Hz)",
    babble: "crowd murmur",
  };
  static AUTO_SECONDS = 5;

  constructor(rate) {
    this.rate = rate;
    this.mode = "off";          // "off" | "manual" | "auto"
    this.type = "pink";
    this.snr = 10;              // dB: speech level over noise level
    this.speech = 0.05;         // running RMS of the speech (before noise)
    this.gain = 0;              // the gain used for the last sample, ramped to avoid clicks
    this.level = 1;             // running RMS of the raw generator output
    this.state = { b: new Float32Array(7), brown: 0, phase: 0, env: [0, 1.3, 2.9] };
    this.t = 0;                 // seconds of audio processed
    this.nextAuto = 0;
    this.log = [];              // [{start, type, snr}] whenever the noise changes (or stops: type null)
    this.onchange = null;
  }

  set(mode, type, snr) {
    this.mode = mode;
    if (type) this.type = type;
    if (snr != null) this.snr = Number(snr);
    this.nextAuto = this.t;     // pick a new auto noise at once
    if (mode !== "auto") this.note();
  }

  get active() { return this.mode !== "off"; }

  note() {
    const entry = { start: Math.round(this.t * 10) / 10, type: this.active ? this.type : null,
      snr: this.active ? this.snr : null };
    const last = this.log[this.log.length - 1];
    if (last && last.type === entry.type && last.snr === entry.snr) return;
    if (!last && !this.active) return;
    if (last && last.start === entry.start) this.log.pop();
    this.log.push(entry);
    if (this.onchange) this.onchange(entry);
  }

  gauss() {
    let u = 0, v = 0;
    while (u === 0) u = Math.random();
    while (v === 0) v = Math.random();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  sample() {
    const st = this.state, w = this.gauss();
    switch (this.type) {
      case "white": return w;
      case "pink": {      // Paul Kellet's filter
        const b = st.b;
        b[0] = 0.99886 * b[0] + w * 0.0555179; b[1] = 0.99332 * b[1] + w * 0.0750759;
        b[2] = 0.96900 * b[2] + w * 0.1538520; b[3] = 0.86650 * b[3] + w * 0.3104856;
        b[4] = 0.55000 * b[4] + w * 0.5329522; b[5] = -0.7616 * b[5] - w * 0.0168980;
        const out = b[0] + b[1] + b[2] + b[3] + b[4] + b[5] + b[6] + w * 0.5362;
        b[6] = w * 0.115926;
        return out;
      }
      case "brown": st.brown = (st.brown + 0.02 * w) * 0.995; return st.brown;
      case "hum": {
        st.phase += 2 * Math.PI * 50 / this.rate;
        if (st.phase > 2 * Math.PI) st.phase -= 2 * Math.PI;
        return Math.sin(st.phase) + 0.5 * Math.sin(3 * st.phase) + 0.25 * Math.sin(5 * st.phase) + 0.05 * w;
      }
      case "babble": {    // pink-ish noise whose loudness rises and falls at syllable rate, like a crowd
        const b = st.b;
        b[0] = 0.97 * b[0] + 0.03 * w; b[1] = 0.6 * b[1] + 0.4 * w;
        const dt = 1 / this.rate;
        st.env = st.env.map((p, k) => p + 2 * Math.PI * [3.1, 4.3, 5.7][k] * dt);
        const env = 1.2 + st.env.reduce((n, p) => n + Math.sin(p), 0) / 2;
        return (3 * b[0] + b[1]) * Math.max(0.2, env);
      }
      default: return 0;
    }
  }

  // Adds noise to one chunk of microphone audio (in place) and returns it.
  mix(data) {
    const seconds = data.length / this.rate;
    let sum = 0;
    for (let i = 0; i < data.length; i += 4) sum += data[i] * data[i];
    const rms = Math.sqrt(sum / Math.ceil(data.length / 4));
    if (rms > 0.01) this.speech = 0.9 * this.speech + 0.1 * rms;   // follow the speaker's level
    if (this.mode === "auto" && this.t >= this.nextAuto) {
      const types = Object.keys(NoiseMixer.TYPES);
      this.type = types[Math.floor(Math.random() * types.length)];
      this.snr = Math.round(Math.random() * 20);
      this.nextAuto = this.t + NoiseMixer.AUTO_SECONDS;
      this.note();
    }
    this.t += seconds;
    const target = this.active ? this.speech / Math.pow(10, this.snr / 20) : 0;
    if (!this.active && this.gain === 0) return data;
    const noise = new Float32Array(data.length);
    let nsum = 0;
    for (let i = 0; i < data.length; i++) { noise[i] = this.sample(); nsum += noise[i] * noise[i]; }
    this.level = 0.8 * this.level + 0.2 * Math.max(1e-6, Math.sqrt(nsum / data.length));
    const end = target / this.level;
    for (let i = 0; i < data.length; i++) {
      const g = this.gain + (end - this.gain) * (i / data.length);
      data[i] += g * noise[i];
    }
    this.gain = end;
    return data;
  }
}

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
    this.noise = new NoiseMixer(this.rate);
    if (this.onready) this.onready(this.noise);
    this.source = this.ctx.createMediaStreamSource(this.stream);
    // ScriptProcessorNode is deprecated but works in every browser without a separate worklet file.
    this.node = this.ctx.createScriptProcessor(4096, 1, 1);
    this.node.onaudioprocess = (e) => {
      const data = new Float32Array(e.inputBuffer.getChannelData(0));
      if (this.onlevel) {
        let sum = 0;
        for (let i = 0; i < data.length; i += 16) sum += data[i] * data[i];
        this.onlevel(Math.min(1, Math.sqrt(sum / (data.length / 16)) * 6));
      }
      this.noise.mix(data);
      this.chunks.push(data);
      this.fresh.push(data);
      this.length += data.length;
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
