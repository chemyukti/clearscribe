"use strict";

const $ = (sel) => document.querySelector(sel);
let CONFIG = null;

// ---------- helpers ----------
function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const c of [].concat(children)) if (c != null) node.append(c);
  return node;
}

function clock(seconds, srt = false) {
  const h = Math.floor(seconds / 3600), m = Math.floor((seconds % 3600) / 60), s = seconds % 60;
  if (srt) {
    const ms = Math.round((s - Math.floor(s)) * 1000);
    return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:` +
      `${String(Math.floor(s)).padStart(2, "0")},${String(ms).padStart(3, "0")}`;
  }
  return `${m + h * 60}:${s.toFixed(1).padStart(4, "0")}`;
}

const pct = (p) => (p == null ? "" : `${Math.round(p * 100)} %`);
const up = (t) => (t || "").toUpperCase();

function setStatus(node, text, isError = false) {
  node.textContent = text;
  node.classList.toggle("error", isError);
}

function language() {
  return CONFIG.languages.find((l) => l.code === $("#lang").value);
}

async function api(path, body) {
  const opts = { method: "POST" };
  if (body instanceof FormData) opts.body = body;
  else { opts.body = JSON.stringify(body); opts.headers = { "Content-Type": "application/json" }; }
  const res = await fetch(path, opts);
  let data = {};
  try { data = await res.json(); } catch { /* not JSON */ }
  if (!res.ok) throw new Error(data.error || `The server answered ${res.status}.`);
  return data;
}

function micError(err) {
  return err && err.name === "NotAllowedError"
    ? "Microphone access was blocked. Allow it in the browser's address bar and try again."
    : `Could not start the microphone (${err.message || err}).`;
}

// Play part of an <audio> element: [start, end] seconds, with a little context around it.
function replayer(player) {
  let stopAt = null;
  player.addEventListener("timeupdate", () => {
    if (stopAt !== null && player.currentTime >= stopAt) { player.pause(); stopAt = null; }
  });
  player.addEventListener("pause", () => { stopAt = null; });
  return (start, end, pad = 1) => {
    if (!player.src) return;
    player.currentTime = Math.max(0, start - pad);
    stopAt = end + pad;
    player.play().catch(() => {});
  };
}

function sentence(text) {
  text = text.trim().replace(/\bi\b/g, "I");
  if (!text) return "";
  const question = /^(what|where|when|why|who|whom|whose|which|how|is|are|am|was|were|do|does|did|can|could|will|would|shall|should|may|might|have|has)\b/i;
  return text[0].toUpperCase() + text.slice(1) + (question.test(text) ? "?" : ".");
}

// Colours of the transcript highlights (the same as the Group 9 app).
const LEGEND = [
  ["likely wrong", "risk-high"], ["check", "risk-mid"], ["edited", "edited"], ["listening…", "listening"],
  ["glossary applied", "g-applied"], ["glossary suggestion", "g-sugg"], ["glossary term", "g-term"],
  ["LLM fix", "llm"], ["LLM suggestion", "llm-pending"], ["deleted", "deleted"],
];

// ---------- clean view ----------
function setClean(on) {
  document.body.classList.toggle("clean", on);
  $("#clean-view").checked = on;
  try { localStorage.setItem("clearscribe-clean", on ? "1" : "0"); } catch { /* storage off */ }
}
$("#clean-view").addEventListener("change", (e) => setClean(e.target.checked));
setClean((() => { try { return localStorage.getItem("clearscribe-clean") !== "0"; } catch { return true; } })());

// ---------- settings ----------
function applyConfig() {
  $("#model-name").textContent = `Speech model: ${CONFIG.asr_model} · error flags: ` +
    (CONFIG.risk_model === "detector" ? "word-error detector" : "model confidence");
  $("#lang").replaceChildren(
    el("option", { value: "en", text: "— (English only)" }),
    ...CONFIG.languages.map((l) => el("option", { value: l.code, text: `${l.name} · ${l.native}` })));
  $("#lang").value = CONFIG.default_language;
  $("#rec-file").accept = `${CONFIG.accept},audio/*`;
  $("#lang").addEventListener("change", () => {
    translations.clear();
    if (R) renderTranscript();
  });
  for (const node of [$("#threshold"), $("#threshold-num")]) node.min = CONFIG.min_flag_threshold;
  $("#threshold-min").textContent = CONFIG.min_flag_threshold;
  setThreshold(CONFIG.flag_threshold);
  $("#use-llm").disabled = !CONFIG.llm.enabled;
  $("#use-llm").parentElement.classList.toggle("off", !CONFIG.llm.enabled);
  $("#llm-description").textContent = CONFIG.llm.enabled
    ? CONFIG.llm.description.replace(/^LLM correction: /, "")
    : "Off on this server: no LLM provider or key is set.";
  $("#legend").replaceChildren(...LEGEND.map(([label, cls]) => el("span", { class: `chip ${cls}`, text: label })));
  if (CONFIG.examples.length) {
    $("#examples").hidden = false;
    $("#examples").replaceChildren(
      el("span", { class: "label", text: `Examples (LibriSpeech, CC BY 4.0). Try the glossary: ${CONFIG.example_glossary}` }),
      el("div", { class: "ex-list" }, CONFIG.examples.map((e) => el("button", {
        type: "button", class: "example", text: e.label, onclick: () => loadExample(e),
      }))));
  }
}

const glossaryMode = () => document.querySelector("input[name=mode]:checked").value;

function glossaryForm() {
  const fd = new FormData();
  fd.append("glossary", $("#glossary").value);
  fd.append("mode", glossaryMode());
  fd.append("aggressive", $("#aggressive").checked ? "1" : "");
  return fd;
}

// ================= Transcription =================
let R = null;                       // transcription result
const matchState = new Map();       // glossary match id -> "integrated" | "pending" | "accepted" | "rejected" | "deleted"
const choice = new Map();           // word index -> replacement text chosen by the user ("" = deleted)
const llmFix = new Map();           // word index -> {text, source, status: "applied" | "pending" | "rejected"}
const translations = new Map();     // English sentence -> translation (for the selected language)
const recReplay = replayer($("#rec-player"));
let threshold = 0.5;                // flag sensitivity (error risk at which a word is flagged)
let recording = null;               // {blob, name} of the audio behind the transcript
let upload = null;                  // {blob, name} in the upload slot, waiting for "Transcribe"
let live = null;                    // the live recording in progress
let llmAsked = false;               // the LLM has seen this transcript
let exported = false;               // the downloads list is shown (and kept up to date)
let sel = null;                     // {kind: "word", i} | {kind: "match", id} | {kind: "group", gid}

// Glossary words as typed, one per line (commas and semicolons also separate), without repeats.
function glossaryTerms() {
  const seen = new Set();
  return $("#glossary").value.split(/[\n,;]+/).map((t) => t.trim()).filter((t) => {
    const key = t.toLowerCase();
    if (!t || seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

function showGlossary() {
  const terms = glossaryTerms();
  const info = $("#glossary-info");
  info.classList.toggle("error", terms.length > CONFIG.max_terms);
  if (!terms.length) { info.textContent = "No glossary: standard transcription."; return; }
  info.replaceChildren(
    el("b", { text: terms.length > CONFIG.max_terms
      ? `Too many terms: ${terms.length}/${CONFIG.max_terms}. Remove some:`
      : `${terms.length}/${CONFIG.max_terms} terms ready:` }), " ",
    ...terms.flatMap((t, k) => [k ? " " : null, el("code", { class: "gterm" }, [
      t,
      el("button", {
        type: "button", class: "x", title: `Delete “${t}” from the glossary`, "aria-label": `Delete ${t}`, text: "×",
        onclick: () => {
          $("#glossary").value = glossaryTerms().filter((x) => x !== t).join("\n");
          showGlossary();
        },
      }),
    ])]).filter((x) => x != null));
}

$("#glossary").addEventListener("input", showGlossary);

function setThreshold(value) {
  const v = Math.min(0.9, Math.max(Number(CONFIG.min_flag_threshold), Number(value)));
  if (Number.isNaN(v)) return;
  threshold = v;
  $("#threshold").value = v;
  $("#threshold-num").value = v;
  if (R) renderAll();
}

$("#threshold").addEventListener("input", (e) => setThreshold(e.target.value));
$("#threshold-num").addEventListener("change", (e) => setThreshold(e.target.value));
$("#threshold-reset").addEventListener("click", () => setThreshold(CONFIG.flag_threshold));

// ---------- tabs ----------
document.querySelectorAll(".tab").forEach((tab) => tab.addEventListener("click", () => {
  if (live) return;
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("on", t === tab));
  $("#tab-live").hidden = tab.dataset.tab !== "live";
  $("#tab-upload").hidden = tab.dataset.tab !== "upload";
}));

function busy(on) {
  $("#rec-file").disabled = on;
  $("#run").disabled = on;
  document.querySelectorAll("#examples button").forEach((b) => { b.disabled = on; });
  document.querySelectorAll(".tab").forEach((b) => { b.disabled = on; });
}

function clearReview() {
  matchState.clear();
  choice.clear();
  llmFix.clear();
  sel = null;
  llmAsked = false;
  $("#llm-status").replaceChildren();
}

function showResult(data) {
  R = data;
  showHeard(R.heard);
  R.glossary_matches.forEach((m) => { if (!matchState.has(m.id)) matchState.set(m.id, m.status); });
  renderAll();
}

function revoke(node, attr) {
  if ((node[attr] || "").startsWith("blob:")) URL.revokeObjectURL(node[attr]);
}

function setRecording(blob, name) {
  recording = { blob, name };
  const player = $("#rec-player");
  revoke(player, "src");
  player.src = URL.createObjectURL(blob);
}

function clearPlayer(player) {
  player.pause();
  revoke(player, "src");
  player.removeAttribute("src");
  player.load();
}

// Put an audio file in the upload slot (the "Transcribe" button sends it).
function setUpload(blob, name) {
  upload = blob ? { blob, name } : null;
  const player = $("#upload-player");
  clearPlayer(player);
  player.hidden = !upload;
  if (upload) player.src = URL.createObjectURL(blob);
}

async function transcribeAudio(blob, name) {
  const status = $("#rec-status");
  if (live) return;
  setStatus(status, "Transcribing… long recordings take a while.");
  $("#rec-mic").disabled = true;
  busy(true);
  try {
    const fd = glossaryForm();
    const noise = noiseSettings(true);
    if (noise) fd.append("noise", JSON.stringify(noise));
    fd.append("audio", blob, name);
    const data = await api("/api/transcribe", fd);
    clearReview();
    translations.clear();
    setRecording(blob, name);
    showResult(data);
    await useHeardMix();
    if (!R.words.length) setStatus(status, "No speech was found in this recording.");
    else if ($("#use-llm").checked) {
      setStatus(status, "Transcript ready; waiting for the LLM…");
      await runLLM();
      setStatus(status, "Done. Click any word to replay and edit it.");
    } else setStatus(status, "Done. Click any word to replay and edit it.");
  } catch (err) {
    setStatus(status, err.message, true);
  } finally {
    $("#rec-mic").disabled = false;
    busy(false);
  }
}

$("#run").addEventListener("click", () => {
  if (upload) transcribeAudio(upload.blob, upload.name);
  else setStatus($("#rec-status"), "Choose an audio file (or an example) first.", true);
});

$("#rec-file").addEventListener("change", (e) => {
  const file = e.target.files[0];
  setUpload(file || null, file ? file.name : null);
});

async function loadExample(example) {
  if (!$("#glossary").value.trim()) {
    $("#glossary").value = CONFIG.example_glossary.split(/,\s*/).join("\n");
    showGlossary();
  }
  try {
    const res = await fetch(example.url);
    if (!res.ok) throw new Error(`The server answered ${res.status}.`);
    const blob = await res.blob();
    $("#rec-file").value = "";
    setUpload(blob, example.file);
    await transcribeAudio(blob, example.file);
  } catch (err) {
    setStatus($("#rec-status"), `Could not load the example (${err.message}).`, true);
  }
}

$("#rec-delete").addEventListener("click", () => {
  if ((!R && !upload) || !confirm("Delete this recording, its transcript and your review changes?")) return;
  if (live) stopLive(true);
  R = null;
  recording = null;
  exported = false;
  clearReview();
  translations.clear();
  clearPlayer($("#rec-player"));
  $("#rec-file").value = "";
  setUpload(null);
  renderAll();
  setStatus($("#rec-status"), "Recording deleted. The server keeps no copy of your audio.");
});

// ---------- live microphone ----------

const LIVE_PIECE_BYTES = 2 * 16000 * 25;   // the server takes at most 30 s per request

async function liveSend(final) {
  const body = new Uint8Array(live.rec.take());
  if (!final && !body.length) return;
  for (let at = 0; at < body.length || (final && at === 0); at += LIVE_PIECE_BYTES) {
    const piece = body.subarray(at, at + LIVE_PIECE_BYTES);
    const last = at + LIVE_PIECE_BYTES >= body.length;
    const res = await fetch(`/api/live/${live.sid}/audio${final && last ? "?final=1" : ""}`, {
      method: "POST", body: piece, headers: { "Content-Type": "application/octet-stream" },
    });
    let data = {};
    try { data = await res.json(); } catch { /* not JSON */ }
    if (!res.ok) throw new Error(data.error || `The server answered ${res.status}.`);
    if (live && !live.cancelled) showResult(data);
    if (final && last) break;
  }
}

function liveTick() {
  if (!live || live.busy) return;
  live.busy = true;
  liveSend(false).catch((err) => {
    setStatus($("#rec-status"), err.message, true);
    stopLive(true);
  }).finally(() => { if (live) live.busy = false; });
}

async function startLive() {
  const status = $("#rec-status");
  const rec = new Recorder();
  try { await rec.start(); } catch (err) { setStatus(status, micError(err), true); return; }
  let data;
  const fd = glossaryForm();
  const noise = noiseSettings(true);
  if (noise) fd.append("noise", JSON.stringify(noise));
  try {
    data = await api("/api/live", fd);
  } catch (err) {
    await rec.stop();
    setStatus(status, err.message, true);
    return;
  }
  clearReview();
  translations.clear();
  recording = null;
  clearPlayer($("#rec-player"));
  live = { rec, sid: data.live.id, busy: false, cancelled: false };
  live.timer = setInterval(liveTick, 1000);
  showNoiseNow(noise);
  if (noise && noiseAuto()) live.noiseTimer = setInterval(() => liveNoise(noiseSettings(true)), NOISE_AUTO_S * 1000);
  live.clock = setInterval(() => { $("#rec-clock").textContent = `Recording ${clock(rec.seconds)}`; }, 200);
  const button = $("#rec-mic");
  button.replaceChildren(el("span", { class: "square" }), " Stop");
  button.classList.add("recording");
  busy(true);
  showResult(data);
  setStatus(status, "Recording… finished sentences appear after each pause.");
}

async function stopLive(cancel = false) {
  const session = live;
  if (!session) return;
  clearInterval(session.timer);
  clearInterval(session.clock);
  clearInterval(session.noiseTimer);
  showNoiseNow(null);
  session.cancelled = cancel;
  const button = $("#rec-mic");
  button.replaceChildren(el("span", { class: "dot" }), " Record");
  button.classList.remove("recording");
  $("#rec-clock").textContent = "";
  await session.rec.stop();
  if (cancel) {
    live = null;
    fetch(`/api/live/${session.sid}`, { method: "DELETE" }).catch(() => {});
    busy(false);
    return;
  }
  button.disabled = true;
  setStatus($("#rec-status"), "Transcribing the last words…");
  try {
    while (session.busy) await new Promise((r) => setTimeout(r, 100));
    await liveSend(true);
    setRecording(session.rec.wav(), "recording.wav");
    await useHeardMix();
    live = null;
    renderAll();
    if (!R || !R.words.length) setStatus($("#rec-status"), "No speech was found in this recording.");
    else {
      if ($("#use-llm").checked) {
        setStatus($("#rec-status"), "Transcript ready; waiting for the LLM…");
        await runLLM();
      }
      setStatus($("#rec-status"), "Recording finished. Click any word to replay and edit it.");
    }
  } catch (err) {
    setStatus($("#rec-status"), err.message, true);
  } finally {
    live = null;
    button.disabled = false;
    busy(false);
  }
}

$("#rec-mic").addEventListener("click", () => (live ? stopLive() : startLive()));

// ---------- added noise (the Group 9 training / test noise, mixed in on the server) ----------
const NOISE_AUTO_S = 5;            // automatic mode: a new noise every 5 s while recording live
let NOISE = null;                  // the choices from /api/noise/options
const noiseAuto = () => document.querySelector("input[name=nz-mode]:checked").value === "auto";
const pickOne = (xs) => xs[Math.floor(Math.random() * xs.length)];

function fillSelect(sel, items) {
  sel.replaceChildren(...items.map((o) => el("option", { value: o.value }, o.label)));
}

// The panel's settings, or null when no noise is mixed in. With fresh=true the automatic mode draws a new one.
function noiseSettings(fresh = false) {
  if (!NOISE || !$("#nz-on").checked) return null;
  if (noiseAuto()) {
    if (!fresh) return null;
    const kinds = NOISE.noises.filter((n) => n.value !== "none");
    const s = { noise1: pickOne(kinds).value, snr1: Math.round(Math.random() * 20),
      room: Math.random() < 0.3 ? pickOne(NOISE.rooms).value : "none", phone: Math.random() < 0.2,
      seed: Math.floor(Math.random() * 1e6) };
    if (s.noise1 === "esc50") s.esc1 = pickOne(NOISE.esc50).value;
    return s;
  }
  const s = { noise1: $("#nz-noise1").value, esc1: $("#nz-esc1").value, snr1: +$("#nz-snr1").value,
    noise2: $("#nz-noise2").value, esc2: $("#nz-esc2").value, snr2: +$("#nz-snr2").value,
    room: $("#nz-room").value, phone: $("#nz-phone").checked, seed: +$("#nz-seed").value || 0 };
  const active = s.noise1 !== "none" || s.noise2 !== "none" || s.room !== "none" || s.phone;
  return active ? s : null;
}

function describeNoise(s) {
  if (!s) return "";
  const name = (v, cat) => (v === "esc50" && cat && cat !== "any" ? `ESC-50 ${cat.replace(/_/g, " ")}`
    : (NOISE.noises.find((n) => n.value === v) || { label: v }).label.replace(/^.*· /, ""));
  const parts = [];
  if (s.noise1 !== "none") parts.push(`${name(s.noise1, s.esc1)} at ${s.snr1} dB`);
  if (s.noise2 && s.noise2 !== "none") parts.push(`${name(s.noise2, s.esc2)} at ${s.snr2} dB`);
  if (s.room && s.room !== "none") parts.push(s.room === "train" ? "simulated room" : "real room");
  if (s.phone) parts.push("phone line");
  return parts.join(" + ");
}

function showNoiseNow(s) {
  const text = s ? `Mixing in: ${describeNoise(s)}.` : "";
  $("#nz-now").textContent = live && s ? `Now ${text.charAt(0).toLowerCase()}${text.slice(1)}` : "";
}

let noiseSent = "";
async function liveNoise(s) {
  if (!live) return;
  const body = JSON.stringify(s || { on: false });
  if (body === noiseSent) return;
  noiseSent = body;
  try {
    await api(`/api/live/${live.sid}/noise`, { noise: s || { on: false } });
    showNoiseNow(s);
  } catch { /* the recording ended */ }
}

function noisePanel() {
  const on = $("#nz-on").checked;
  $("#nz-body").classList.toggle("off", !on);
  const auto = noiseAuto();
  $("#nz-auto-info").hidden = !auto;
  document.querySelectorAll("#nz-presets, .nz-grid").forEach((n) => { n.hidden = auto; });
  $("#nz-esc1-row").hidden = $("#nz-noise1").value !== "esc50";
  $("#nz-esc2-row").hidden = $("#nz-noise2").value !== "esc50";
  $("#nz-snr2-row").hidden = $("#nz-noise2").value === "none";
  $("#nz-snr1-num").textContent = `${$("#nz-snr1").value} dB`;
  $("#nz-snr2-num").textContent = `${$("#nz-snr2").value} dB`;
  const s = noiseSettings();
  $("#nz-state").textContent = !on ? "" : auto ? "· automatic" : s ? `· ${describeNoise(s)}` : "";
  if (live && !auto) liveNoise(s);
  else if (live && auto && !live.noiseTimer && on) {
    liveNoise(noiseSettings(true));
    live.noiseTimer = setInterval(() => liveNoise(noiseSettings(true)), NOISE_AUTO_S * 1000);
  }
  if (live && (!on || !auto) && live.noiseTimer) { clearInterval(live.noiseTimer); live.noiseTimer = null; }
  if (live && !on) liveNoise(null);
}

function applyPreset(p) {
  const set = (id, v) => { $(id).value = v; };
  set("#nz-noise1", p.noise1 || "none"); set("#nz-esc1", p.esc1 || "any"); set("#nz-snr1", p.snr1 ?? 10);
  set("#nz-noise2", p.noise2 || "none"); set("#nz-esc2", p.esc2 || "any"); set("#nz-snr2", p.snr2 ?? 15);
  set("#nz-room", p.room || "none");
  $("#nz-phone").checked = !!p.phone;
  $("#nz-on").checked = true;
  document.querySelector("input[name=nz-mode][value=manual]").checked = true;
  noisePanel();
}

fetch("/api/noise/options").then((r) => (r.ok ? r.json() : null)).then((opts) => {
  if (!opts) { $("#noise-panel").hidden = true; return; }
  NOISE = opts;
  const noises = opts.noises.map((n) => ({ ...n, label: n.label }));
  fillSelect($("#nz-noise1"), noises);
  fillSelect($("#nz-noise2"), noises);
  fillSelect($("#nz-esc1"), opts.esc50);
  fillSelect($("#nz-esc2"), opts.esc50);
  fillSelect($("#nz-room"), opts.rooms);
  [$("#nz-noise1"), $("#nz-noise2")].forEach((sel) => [...sel.options].forEach((o) => {
    const n = opts.noises.find((x) => x.value === o.value);
    if (n && n.role) o.className = n.role === "training" ? "opt-train" : "opt-test";
  }));
  $("#nz-presets").replaceChildren(...Object.entries(opts.presets).map(([name, p]) =>
    el("button", { type: "button", class: "preset", onclick: () => applyPreset(p) }, name)));
  noisePanel();
}).catch(() => { $("#noise-panel").hidden = true; });

["#nz-on", "#nz-noise1", "#nz-noise2", "#nz-esc1", "#nz-esc2", "#nz-room", "#nz-phone", "#nz-seed"]
  .forEach((id) => $(id).addEventListener("change", noisePanel));
["#nz-snr1", "#nz-snr2"].forEach((id) => {
  $(id).addEventListener("input", () => { $(`${id}-num`).textContent = `${$(id).value} dB`; });
  $(id).addEventListener("change", noisePanel);
});
document.querySelectorAll("input[name=nz-mode]").forEach((r) => r.addEventListener("change", noisePanel));

// With added noise, the replay, the word clips and the exported recording are the mix the model heard.
async function useHeardMix() {
  if (!R || !R.heard) return;
  try {
    const res = await fetch(R.heard.audio.mix);
    if (res.ok) setRecording(await res.blob(), "recording_with_noise.wav");
  } catch { /* keep the clean recording */ }
}

// "What the model heard": the clean input, the noise and the mix the model transcribed.
function showHeard(h) {
  const box = $("#heard");
  box.hidden = !h;
  if (!h || box.dataset.id === h.id) return;
  box.dataset.id = h.id;
  $("#heard-snr").textContent = h.snr_db == null ? "–" : `${h.snr_db.toFixed(1)} dB`;
  $("#heard-cond").textContent = h.condition;
  $("#heard-parts").replaceChildren(...(h.parts.length > 1 ? h.parts.map((p) =>
    el("li", {}, `from ${clock(p.start)}: ${p.condition}`)) : []));
  $("#heard-notes").textContent = h.notes.length ? `Sources: ${h.notes.join("; ")}` : "";
  for (const k of ["clean", "noise", "mix"]) $(`#heard-${k}`).src = h.audio[k];
  $("#heard-diff").hidden = true;
  $("#heard-compare").disabled = false;
}

$("#heard-compare").addEventListener("click", async () => {
  const box = $("#heard");
  const btn = $("#heard-compare");
  const out = $("#heard-diff");
  btn.disabled = true;
  out.hidden = false;
  out.replaceChildren("Transcribing the clean version…");
  try {
    const d = await api(`/api/heard/${box.dataset.id}/compare`, {});
    const words = d.ops.flatMap((o) => (o.op === "equal" ? [el("span", {}, `${o.clean} `)] : [
      o.clean ? el("del", { title: "clean" }, o.clean) : "", o.noisy ? el("ins", { title: "with noise" }, o.noisy) : "", " "]));
    out.replaceChildren(
      el("p", { class: "info" }, `The noise changed ${d.changed} of ${d.words} words (${d.changed_pct} %). `
        + "Struck through: the clean transcript; underlined: what the model heard with the noise."),
      el("p", { class: "diff-text" }, words));
  } catch (err) {
    out.replaceChildren(err.message);
    btn.disabled = false;
  }
});

// ---------- review state ----------
const applied = (m) => ["integrated", "accepted"].includes(matchState.get(m.id));
const deleted = (m) => matchState.get(m.id) === "deleted";
const pending = (m) => matchState.get(m.id) === "pending";
// Words hidden behind a glossary match that is written in, or deleted.
const covers = (m) => applied(m) || deleted(m);
const flagged = (w) => w.risk >= threshold;
const likelyWrong = (w) => w.risk >= Math.max(threshold, CONFIG.likely_wrong);

// A word the user deleted keeps an empty replacement in `choice`.
const isDeleted = (w) => choice.get(w.i) === "";
const llmApplied = (w) => llmFix.has(w.i) && llmFix.get(w.i).status === "applied" && choice.get(w.i) === llmFix.get(w.i).text;
const llmPending = (w) => llmFix.has(w.i) && llmFix.get(w.i).status === "pending" && !choice.has(w.i);

// Change a word (null: back to what was heard); an LLM suggestion for it is then used or set aside.
function setWord(w, text) {
  if (text === null || text === w.text) choice.delete(w.i); else choice.set(w.i, text);
  const fix = llmFix.get(w.i);
  if (fix) fix.status = choice.has(w.i) && choice.get(w.i) === fix.text ? "applied" : "rejected";
}

function coveredWords() {
  const covered = new Set();
  R.glossary_matches.filter(covers).forEach((m) => { for (let k = m.a_start; k < m.a_end; k++) covered.add(k); });
  return covered;
}

// Word index -> the pending glossary match whose heard words it is.
function pendingWords() {
  const out = new Map();
  R.glossary_matches.filter(pending).forEach((m) => { for (let k = m.a_start; k < m.a_end; k++) out.set(k, m); });
  return out;
}

// Words that already spell a glossary term (the term was heard as it is).
function termWords() {
  const out = new Set();
  const shown = R.words.map((w) => (choice.get(w.i) ?? w.text).toLowerCase());
  for (const term of R.glossary || []) {
    const parts = term.toLowerCase().split(/\s+/).filter(Boolean);
    if (!parts.length) continue;
    for (let i = 0; i + parts.length <= shown.length; i++) {
      if (parts.every((p, k) => shown[i + k] === p)) for (let k = 0; k < parts.length; k++) out.add(i + k);
    }
  }
  return out;
}

const matchById = (id) => R.glossary_matches.find((m) => m.id === id);
const groupParts = (gid) => R.glossary_matches.filter((m) => m.group === gid);
// The glossary matches a selection stands for (none for a word).
function selMatches() {
  if (!sel || !R) return [];
  if (sel.kind === "match") return [matchById(sel.id)].filter(Boolean);
  if (sel.kind === "group") return groupParts(sel.gid);
  return [];
}
const selWord = () => (sel && sel.kind === "word" && R ? R.words[sel.i] : null);
const selectMatch = (m) => (m.group ? { kind: "group", gid: m.group } : { kind: "match", id: m.id });

// The transcript as pieces (plain words and glossary matches, in word order) for one segment.
function pieces(first, last) {
  const covered = coveredWords();
  const isLastSeg = last === R.words.length;
  const out = [];
  for (let i = first; i <= last; i++) {
    if (i < last || isLastSeg) {
      for (const m of R.glossary_matches) if (m.a_start === i) out.push({ kind: "match", m });
    }
    if (i === last) break;
    if (!covered.has(i)) out.push({ kind: "word", w: R.words[i] });
  }
  return out;
}

function segmentText(seg) {
  return sentence(pieces(seg.first, seg.last).map((p) => {
    if (p.kind === "word") return choice.get(p.w.i) ?? p.w.text;
    return applied(p.m) ? p.m.suggested_text : "";
  }).filter(Boolean).join(" "));
}

// The standard decode as heard (no glossary, no edits), one sentence per segment.
const standardText = () => R.segments.map((s) =>
  sentence(R.words.slice(s.first, s.last).map((w) => w.text).join(" "))).filter(Boolean);

function isSelected(kind, key) {
  if (!sel) return false;
  if (kind === "word") return sel.kind === "word" && sel.i === key;
  const m = key;
  return (sel.kind === "match" && sel.id === m.id) || (sel.kind === "group" && sel.gid === m.group);
}

function pick(next, start, end) {
  sel = next;
  recReplay(start, end);
  renderAll();
  const box = $("#edit");
  const w = selWord();
  box.value = w ? (isDeleted(w) ? "" : up(choice.get(w.i) ?? w.text)) : "";
}

function wordNode(w, gsugg, gterm) {
  const changed = choice.has(w.i);
  const gone = isDeleted(w);
  const replaced = changed && !gone;
  const fix = llmFix.get(w.i);
  let cls = "tok";
  if (gone) cls += " deleted";
  else if (llmApplied(w)) cls += " llm";
  else if (replaced) cls += " edited";
  else if (llmPending(w)) cls += " llm-pending";
  else if (gsugg) cls += " g-sugg";
  else if (flagged(w)) cls += likelyWrong(w) ? " risk-high" : " risk-mid";
  else if (gterm) cls += " g-term";
  const useMatch = gsugg && !changed && !llmPending(w);
  if (useMatch ? isSelected("match", gsugg) : isSelected("word", w.i)) cls += " selected";
  const title = gone ? "deleted · click to restore or replay"
    : llmApplied(w) ? `LLM fix (${fix.source}) · heard “${w.text}”`
    : replaced ? `edited · heard “${w.text}”`
    : llmPending(w) ? `the LLM suggests “${fix.text || "(delete)"}” · error risk ${pct(w.risk)}`
    : useMatch ? `glossary suggestion “${gsugg.suggested_text}” · model ${pct(gsugg.prediction)}`
    : `error risk ${pct(w.risk)} · confidence ${pct(w.confidence)}`;
  return el("span", {
    class: cls, title, text: up(replaced ? choice.get(w.i) : w.text), "data-i": w.i,
    onclick: () => (useMatch ? pick(selectMatch(gsugg), gsugg.start, gsugg.end) : pick({ kind: "word", i: w.i }, w.start, w.end)),
  });
}

function matchNode(m) {
  const state = matchState.get(m.id);
  const selected = isSelected("match", m) ? " selected" : "";
  const onclick = () => pick(selectMatch(m), m.start, m.end);
  if (state === "deleted") {
    return el("span", { class: `tok deleted${selected}`, title: "deleted · click to select, then Revert / undo",
      text: up(m.standard_text || m.suggested_text), onclick });
  }
  if (applied(m)) {
    return el("span", { class: `tok g-applied${selected}`,
      title: `glossary · model ${pct(m.prediction)} · heard “${m.standard_text || "(nothing)"}”`,
      text: up(m.suggested_text), onclick });
  }
  // a pending match with nothing heard: show the suggestion itself, else its heard words are coloured
  if (state === "pending" && m.a_end === m.a_start) {
    return el("span", { class: `tok g-sugg${selected}`, title: `glossary suggestion · model ${pct(m.prediction)}`,
      text: `[${up(m.suggested_text)}?]`, onclick });
  }
  return null;
}

function renderTranscript() {
  const box = $("#transcript");
  if (!R) {
    box.replaceChildren(el("p", { class: "empty", text: "Record or upload audio to see the transcript here." }));
    $("#final").value = "";
    $("#translation-block").hidden = true;
    renderSelection();
    return;
  }
  const lang = language();
  const gsugg = pendingWords();
  const gterm = termWords();
  const lines = R.segments.map((seg) => {
    const nodes = [];
    for (const p of pieces(seg.first, seg.last)) {
      const n = p.kind === "word" ? wordNode(p.w, gsugg.get(p.w.i), gterm.has(p.w.i)) : matchNode(p.m);
      if (n) nodes.push(" ", n);
    }
    seg.text = segmentText(seg);
    return el("div", { class: "seg" }, [
      el("button", { type: "button", class: "time", text: clock(seg.start), title: "Replay this sentence",
        onclick: () => recReplay(seg.start, seg.end, 0.2) }),
      ...nodes,
    ]);
  });
  if (live && R.live && R.live.partial) {
    lines.push(el("div", { class: "seg" }, [
      el("span", { class: "time muted", text: clock(R.live.transcribed) }), " ",
      el("span", { class: "tok listening", text: up(R.live.partial) }),
    ]));
  }
  box.replaceChildren(...(lines.length ? lines
    : [el("p", { class: "empty", text: live ? "Listening…" : "No speech was found." })]));
  $("#final").value = R.segments.map((s) => s.text).filter(Boolean).join("\n");
  $("#translation-block").hidden = !lang;
  if (lang) {
    $("#translation-title").textContent = `Translation (${lang.name})`;
    const tr = $("#final-tr");
    tr.dir = lang.rtl ? "rtl" : "ltr";
    tr.lang = lang.code;
    tr.value = R.segments.filter((s) => s.text)
      .map((s) => (translations.has(s.text) ? translations.get(s.text) : "translating…")).join("\n");
  }
  renderSelection();
  if (exported) updateDownloads();
  if (!live) translateMissing();
}

let translating = false;
async function translateMissing() {
  const lang = language();
  if (!lang || translating || !R) return;
  const todo = [...new Set(R.segments.map((s) => s.text).filter((t) => t && !translations.has(t)))];
  if (!todo.length) return;
  translating = true;
  try {
    const data = await api("/api/translate", { lang: lang.code, texts: todo, keep: R.glossary });
    if (language() === lang) todo.forEach((t, k) => translations.set(t, data.translations[k]));
  } catch (err) {
    setStatus($("#rec-status"), `Translation failed: ${err.message}`, true);
    translating = false;
    return;
  }
  translating = false;
  renderTranscript();
}

// ---------- the selected word or glossary term ----------
function renderSelection() {
  const info = $("#sel-info");
  const alts = $("#alternatives");
  alts.replaceChildren();
  const w = selWord();
  const ms = selMatches();
  if (!R || (!w && !ms.length)) {
    info.textContent = R ? "Click a word in the transcript or a row in the review queue to select it." : "";
    return;
  }
  if (w) {
    const gone = isDeleted(w);
    const now = gone ? "(deleted)" : choice.get(w.i) ?? w.text;
    const fix = llmFix.get(w.i);
    info.replaceChildren(
      el("b", { text: `“${up(now)}”` }),
      ` at ${clock(w.start)} · error risk ${pct(w.risk)} · confidence ${pct(w.confidence)}`,
      now !== w.text ? ` · heard “${up(w.text)}”` : "",
      fix ? ` · LLM (${fix.source}): “${up(fix.text) || "(delete)"}”, ${fix.status}` : "");
    const options = [];
    if (fix && fix.text) options.push({ text: fix.text, cls: "llm", note: "LLM" });
    for (const a of w.alternatives || []) {
      if (!options.some((o) => o.text.toLowerCase() === a.text.toLowerCase())) {
        options.push({ text: a.text, cls: a.source, note: pct(a.prediction) });
      }
    }
    alts.replaceChildren(...options.map((o) => el("button", {
      type: "button", class: `option ${o.cls}${choice.get(w.i) === o.text ? " on" : ""}`,
      title: o.cls === "llm" ? "suggested by the LLM" : o.cls === "glossary" ? "from your glossary" : "the model's other reading",
      onclick: () => { $("#edit").value = up(o.text); doReplace(o.text); },
    }, [up(o.text), el("small", { text: ` ${o.note}` })])));
    return;
  }
  const first = ms[0], lastM = ms[ms.length - 1];
  const [heard, term] = sel.kind === "group" ? first.group_text : [first.standard_text, first.suggested_text];
  const states = [...new Set(ms.map((m) => statusLabel(matchState.get(m.id))))].join(" / ");
  info.replaceChildren(
    el("b", { text: `Glossary term “${term}”` }),
    ` at ${clock(first.start)}–${clock(lastM.end)} · heard “${up(heard) || "(nothing)"}” · model ${pct(first.prediction)}`,
    first.kind === "spot" ? " · spotted" : "", ` · ${states}. Accept or Reject it below, or type a correction.`);
}

const statusLabel = (s) => ({ integrated: "applied", accepted: "applied", pending: "pending",
  rejected: "rejected", deleted: "deleted" }[s] || s);

function hint(text) { setStatus($("#rec-status"), text); }
const HINT_SELECT = "Click a word in the transcript or a row in the review queue first.";
const HINT_NOTHING = "This word has no glossary / LLM suggestion to accept or reject. To correct it, type the " +
  "right word in the box and press Replace (or press Delete).";

function doReplace(text = $("#edit").value.trim()) {
  const w = selWord();
  const ms = selMatches();
  if (!w && !ms.length) return hint(HINT_SELECT);
  // the box shows words in capitals, as the transcript does: typed capitals are stored in lower case
  if (text === text.toUpperCase()) text = text.toLowerCase();
  if (w) {
    if (!text) setWord(w, "");
    else setWord(w, text.toLowerCase() === w.text.toLowerCase() ? null : text);
  } else {
    const a = Math.min(...ms.map((m) => m.a_start)), b = Math.max(...ms.map((m) => m.a_end));
    if (b <= a) return hint("Nothing was heard here: Accept or Reject the suggestion instead.");
    ms.forEach((m) => matchState.set(m.id, "rejected"));
    for (let k = a; k < b; k++) setWord(R.words[k], k === a ? (text || "") : "");
    sel = { kind: "word", i: a };
  }
  renderAll();
}

function doDelete() {
  const w = selWord();
  const ms = selMatches();
  if (!w && !ms.length) return hint(HINT_SELECT);
  if (w) setWord(w, "");
  else ms.forEach((m) => matchState.set(m.id, "deleted"));
  $("#edit").value = "";
  renderAll();
}

function doRevert() {
  const w = selWord();
  const ms = selMatches();
  if (!w && !ms.length) return hint(HINT_SELECT);
  if (w) {
    choice.delete(w.i);
    if (llmFix.has(w.i)) llmFix.get(w.i).status = "pending";
    $("#edit").value = up(w.text);
  } else {
    for (const m of ms) {
      const state = matchState.get(m.id);
      matchState.set(m.id, state !== m.status ? m.status : "pending");
      for (let k = m.a_start; k < m.a_end; k++) choice.delete(k);
    }
  }
  renderAll();
}

function doAccept(ok) {
  const w = selWord();
  const ms = selMatches();
  if (!w && !ms.length) return hint(HINT_SELECT);
  if (ms.length) ms.forEach((m) => matchState.set(m.id, ok ? "accepted" : "rejected"));
  else {
    const fix = llmFix.get(w.i);
    if (!fix) return hint(HINT_NOTHING);
    if (ok) setWord(w, fix.text);
    else {
      if (choice.get(w.i) === fix.text) choice.delete(w.i);
      fix.status = "rejected";
    }
  }
  renderAll();
}

$("#b-rep").addEventListener("click", () => doReplace());
$("#b-del").addEventListener("click", doDelete);
$("#b-rev").addEventListener("click", doRevert);
$("#b-acc").addEventListener("click", () => doAccept(true));
$("#b-rej").addEventListener("click", () => doAccept(false));
$("#edit").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); doReplace(); } });

// ---------- review queue ----------
function queueRows() {
  const rows = [];
  const groups = new Map();
  for (const m of R.glossary_matches) {
    if (m.group) {
      if (!groups.has(m.group)) groups.set(m.group, []);
      groups.get(m.group).push(m);
      continue;
    }
    rows.push({ start: m.start, items: [matchRow(m, m.id, m.standard_text, m.suggested_text)] });
  }
  for (const [gid, parts] of groups) {
    const first = parts[0];
    const states = [...new Set(parts.map((m) => statusLabel(matchState.get(m.id))))];
    rows.push({ start: first.start, items: [
      { ref: gid, time: first.start, type: "glossary · whole term", heard: first.group_text[0], sugg: first.group_text[1],
        score: `model ${pct(first.prediction)}`, status: states.length === 1 ? states[0] : "mixed",
        sel: { kind: "group", gid }, replay: [first.start, parts[parts.length - 1].end], cls: "group" },
      ...parts.map((m) => ({ ...matchRow(m, `└ ${m.id}`, m.standard_text, m.suggested_text), cls: "part" })),
    ] });
  }
  const covered = coveredWords();
  for (const w of R.words) {
    if (covered.has(w.i)) continue;
    const fix = llmFix.get(w.i);
    const changed = choice.has(w.i);
    if (!(flagged(w) || changed || fix)) continue;
    let type, sugg, status;
    if (fix) {
      type = fix.source === "free" ? "LLM (free)" : "LLM";
      sugg = fix.text || "(delete)";
      status = llmApplied(w) ? "applied" : changed ? (isDeleted(w) ? "deleted" : "edited") : fix.status;
    } else if (changed) {
      type = "edit";
      sugg = isDeleted(w) ? "(deleted)" : choice.get(w.i);
      status = isDeleted(w) ? "deleted" : "edited";
    } else {
      type = "flag";
      sugg = (w.alternatives || [])[0] ? w.alternatives[0].text : "";
      status = "to check";
    }
    rows.push({ start: w.start, items: [{ ref: `w${w.i}`, time: w.start, type, heard: w.text, sugg,
      score: `risk ${pct(w.risk)}`, status, sel: { kind: "word", i: w.i }, replay: [w.start, w.end],
      cls: likelyWrong(w) && status === "to check" ? "hot" : "" }] });
  }
  rows.sort((a, b) => a.start - b.start);
  return rows.flatMap((r) => r.items);
}

function matchRow(m, ref, heard, sugg) {
  const state = matchState.get(m.id);
  return { ref, time: m.start, type: m.kind === "spot" ? "glossary (spotted)" : "glossary", heard: heard || "(nothing)",
    sugg, score: `model ${pct(m.prediction)}`, status: statusLabel(state), sel: { kind: "match", id: m.id },
    replay: [m.start, m.end] };
}

const sameSel = (a, b) => a && b && a.kind === b.kind && a.i === b.i && a.id === b.id && a.gid === b.gid;

function renderQueue() {
  const body = $("#queue");
  if (!R) { body.replaceChildren(el("tr", { class: "empty" }, el("td", { colspan: 7, text: "Empty" }))); return; }
  const rows = queueRows();
  if (!rows.length) {
    body.replaceChildren(el("tr", { class: "empty" }, el("td", { colspan: 7,
      text: live ? "Nothing to review yet." : "Nothing to review: every word was clear." })));
    return;
  }
  body.replaceChildren(...rows.map((r) => el("tr", {
    class: `${r.cls || ""} st-${r.status.replace(/\s+/g, "-")}${sameSel(sel, r.sel) ? " selected" : ""}`,
    onclick: () => {
      pick(r.sel, ...r.replay);
      if (r.sel.kind !== "word") $("#edit").value = "";
    },
  }, [r.ref, clock(r.time), r.type, up(r.heard), up(r.sugg), r.score, r.status].map((t) => el("td", { text: t })))));
}

// ---------- glossary details, stats ----------
function renderTerms() {
  const box = $("#gstat");
  if (!R || !R.terms.length) {
    box.textContent = "No glossary.";
    $("#boosted").replaceChildren();
    return;
  }
  const labels = { heard: "heard as is", integrated: "in the transcript", suggested: "to review", not_heard: "not heard" };
  box.replaceChildren(
    el("b", { text: `Mode: ${R.mode === "apply" ? "apply" : "suggest only"}${R.aggressive ? " · aggressive spotting" : ""}` }),
    el("ul", { class: "terms" }, R.terms.map((t) => el("li", { class: `term ${t.status}` }, [
      el("code", { text: t.term }), ` ${labels[t.status] || t.status}`,
      t.prediction != null && t.status !== "heard" ? ` · model ${pct(t.prediction)}` : "",
    ]))));
  $("#boosted").replaceChildren(...(R.boosted.length
    ? R.boosted.flatMap((w, k) => [k ? " " : null,
      el("span", { class: `tok${w.diff ? " differs" : ""}`, title: w.diff ? "differs from the standard decode" : null,
        text: up(w.text) })]).filter((x) => x != null)
    : [el("span", { class: "muted", text: "No boosted decode (no glossary terms)." })]));
}

function renderStats() {
  if (!R) { $("#rec-stats").replaceChildren(); return; }
  const nFlagged = R.words.filter(flagged).length;
  const edits = choice.size + [...matchState.entries()].filter(([id, s]) => {
    const m = matchById(id);
    return m && s !== m.status;
  }).length;
  const inText = R.glossary_matches.filter(applied).length;
  const toReview = R.glossary_matches.filter(pending).length;
  const llmN = R.words.filter(llmApplied).length;
  const rtf = R.timing.real_time_factor;
  const b = (t) => el("b", { text: t });
  const parts = [[b("Audio"), ` ${clock(R.duration)}`], [b("words"), ` ${R.words.length}`], [b("flagged"), ` ${nFlagged}`],
    [b("glossary"), ` ${inText} in transcript`], [`${toReview} to review`], [b("LLM fixes"), ` ${llmN}`],
    [b("edits"), ` ${edits}`], [b("segments"), ` ${R.segments.length}`]];
  if (rtf != null) parts.push([`real-time factor ${rtf.toFixed(2)}`]);
  if (R.live && live) parts.push([b("live"), ` ${clock(R.live.transcribed)} transcribed`]);
  if (R.heard) parts.push([b("added noise"), ` ${R.heard.condition}`,
    R.heard.snr_db != null ? ` (measured SNR ${R.heard.snr_db.toFixed(1)} dB)` : ""]);
  $("#rec-stats").replaceChildren(...parts.flatMap((p, k) => [k ? " · " : null, ...p]).filter((x) => x != null));
}

// ---------- export ----------
function exportJson() {
  const lang = language();
  return {
    duration: R.duration,
    glossary: R.glossary,
    glossary_mode: R.mode,
    aggressive_spotting: R.aggressive,
    risk_model: R.risk_model,
    flag_threshold: threshold,
    language: lang ? lang.code : null,
    segments: R.segments.map((s) => ({ start: s.start, end: s.end, text: s.text,
      translation: lang && translations.has(s.text) ? translations.get(s.text) : null })),
    words: R.words.map((w) => ({
      i: w.i, heard: w.text, text: choice.get(w.i) ?? w.text, start: w.start, end: w.end,
      confidence: w.confidence, risk: w.risk, flagged: flagged(w), edited: choice.has(w.i),
      llm: llmFix.has(w.i) ? llmFix.get(w.i) : null,
    })),
    glossary_matches: R.glossary_matches.map((m) => ({
      id: m.id, group: m.group || null, heard: m.standard_text, term: m.suggested_text, start: m.start, end: m.end,
      prediction: m.prediction, kind: m.kind, state: matchState.get(m.id),
    })),
    terms: R.terms,
    timing: R.timing,
    added_noise: R.heard ? { condition: R.heard.condition, snr_db: R.heard.snr_db, parts: R.heard.parts,
      notes: R.heard.notes } : null,
  };
}

const downloadUrls = [];
function updateDownloads() {
  downloadUrls.splice(0).forEach((u) => URL.revokeObjectURL(u));
  const list = $("#downloads");
  if (!R || !exported) { list.replaceChildren(); return; }
  const lang = language();
  const tr = (t) => (lang && translations.has(t) ? translations.get(t) : "");
  const txt = R.segments.map((s) => `[${clock(s.start)}] ${s.text}` + (tr(s.text) ? `\n${tr(s.text)}` : ""))
    .join("\n\n");
  const srt = R.segments.map((s, i) =>
    `${i + 1}\n${clock(s.start, true)} --> ${clock(s.end + 0.3, true)}\n${s.text}` +
    (tr(s.text) ? `\n${tr(s.text)}` : "") + "\n").join("\n");
  const json = JSON.stringify(exportJson(), null, 2);
  const files = [
    ["clearscribe-transcript.txt", new Blob([txt + "\n"], { type: "text/plain;charset=utf-8" })],
    ["clearscribe-transcript.srt", new Blob([srt], { type: "text/plain;charset=utf-8" })],
    ["clearscribe-transcript.json", new Blob([json + "\n"], { type: "application/json;charset=utf-8" })],
  ];
  if (R.glossary.length) {
    files.push(["transcript_standard_no_glossary.txt",
      new Blob([standardText().join("\n") + "\n"], { type: "text/plain;charset=utf-8" })]);
  }
  if (recording) files.push([recording.name, recording.blob]);
  list.replaceChildren(...files.map(([name, blob]) => {
    const url = URL.createObjectURL(blob);
    downloadUrls.push(url);
    return el("li", {}, [el("a", { href: url, download: name, text: name }),
      el("span", { class: "muted", text: ` ${(blob.size / 1024).toFixed(1)} KB` })]);
  }));
}

$("#b-exp").addEventListener("click", () => {
  if (!R) return hint("Record or upload audio first.");
  exported = true;
  updateDownloads();
});

function renderAll() {
  renderTerms();
  renderStats();
  renderQueue();
  renderTranscript();
  if (!exported) updateDownloads();
}

// ---------- LLM correction ----------
function transcriptForLLM() {
  const hidden = new Map();         // word index -> text shown in its place ("" = hidden)
  for (const m of R.glossary_matches.filter(covers)) {
    for (let k = m.a_start; k < m.a_end; k++) hidden.set(k, "");
    if (applied(m) && m.a_end > m.a_start) hidden.set(m.a_start, m.suggested_text);
  }
  return R.words.map((w) => (hidden.has(w.i)
    ? { text: hidden.get(w.i), locked: true }
    : { text: choice.get(w.i) ?? w.text, risk: w.risk, alternatives: w.alternatives, locked: choice.has(w.i) }));
}

function llmStatus(text, again = true) {
  $("#llm-status").replaceChildren(text, again && R && CONFIG.llm.enabled && !live
    ? el("button", { type: "button", class: "link", text: "ask again", onclick: () => runLLM() }) : null);
}

async function runLLM() {
  if (!R || !R.words.length || !CONFIG.llm.enabled) return;
  llmAsked = true;
  llmStatus("Asking the LLM about the flagged words…", false);
  try {
    const data = await api("/api/llm", {
      words: transcriptForLLM(), segments: R.segments.map((s) => ({ first: s.first, last: s.last })),
      glossary: R.glossary, threshold,
    });
    const terms = new Map(R.glossary.map((t) => [t.toLowerCase(), t]));
    for (const f of data.fixes) {
      const w = R.words[f.i];
      const text = terms.get(f.new) || f.new;
      const auto = f.source === "glossary" && R.mode === "apply";
      llmFix.set(f.i, { text, source: f.source, status: auto ? "applied" : "pending" });
      if (auto) choice.set(w.i, text);
    }
    const n = data.fixes.length;
    llmStatus(`LLM: ${data.asked} flagged word${data.asked === 1 ? "" : "s"} asked · ` +
      `${n} suggestion${n === 1 ? "" : "s"} (purple) · ${data.status} · `);
    renderAll();
  } catch (err) {
    llmStatus(`LLM correction failed: ${err.message} · `);
  }
}

$("#use-llm").addEventListener("change", (e) => {
  if (e.target.checked && R && !live && !llmAsked) runLLM();
});

// ---------- start ----------
renderTranscript();
renderQueue();
fetch("/api/config").then((r) => r.json()).then((cfg) => { CONFIG = cfg; applyConfig(); showGlossary(); })
  .catch(() => setStatus($("#rec-status"), "Could not reach the ClearScribe server.", true));
