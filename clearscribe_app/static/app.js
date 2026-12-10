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

const pct = (p) => (p == null ? "" : `${Math.round(p * 100)}%`);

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
  return (start, end, pad = 0.25) => {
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
  const slider = $("#threshold");
  slider.min = CONFIG.min_flag_threshold;
  slider.value = threshold = CONFIG.flag_threshold;
  showThreshold();
  $("#llm-option").hidden = !CONFIG.llm.enabled;
  $("#llm-description").textContent = CONFIG.llm.enabled ? `(${CONFIG.llm.description.replace(/^LLM correction: /, "")})` : "";
  if (CONFIG.examples.length) {
    $("#examples").hidden = false;
    $("#examples").replaceChildren("Try an example (LibriSpeech, CC BY 4.0): ", ...CONFIG.examples.flatMap((e, k) => [
      k ? " · " : null,
      el("button", { type: "button", class: "small secondary", text: e.label, onclick: () => loadExample(e) }),
    ]).filter(Boolean));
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
let live = null;                    // the live recording in progress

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
  $("#term-count").textContent = terms.length;
  $("#term-count").parentElement.classList.toggle("error", terms.length > CONFIG.max_terms);
  $("#glossary-chips").replaceChildren(...terms.map((t) => el("span", { class: "chip gterm" }, [
    t,
    el("button", {
      type: "button", class: "x", title: `Delete “${t}” from the glossary`, "aria-label": `Delete ${t}`, text: "×",
      onclick: () => {
        $("#glossary").value = glossaryTerms().filter((x) => x !== t).join("\n");
        showGlossary();
      },
    }),
  ])));
}

$("#glossary").addEventListener("input", showGlossary);

function showThreshold() {
  $("#threshold-value").textContent = `flag words with an error risk of ${pct(threshold)} or more`;
}

$("#threshold").addEventListener("input", (e) => {
  threshold = Number(e.target.value);
  showThreshold();
  if (R) renderAll();
});

function busy(on) {
  $("#rec-file").disabled = on;
  document.querySelectorAll("#examples button").forEach((b) => { b.disabled = on; });
}

function clearReview() {
  matchState.clear();
  choice.clear();
  llmFix.clear();
  selected = null;
  $("#word-bar").hidden = true;
  $("#llm-status").textContent = "";
}

function showResult(data) {
  R = data;
  R.glossary_matches.forEach((m) => { if (!matchState.has(m.id)) matchState.set(m.id, m.status); });
  $("#rec-result").hidden = false;
  renderAll();
}

function setRecording(blob, name) {
  recording = { blob, name };
  const player = $("#rec-player");
  if (player.src.startsWith("blob:")) URL.revokeObjectURL(player.src);
  player.src = URL.createObjectURL(blob);
  const link = $("#rec-wav");
  if (link.href.startsWith("blob:")) URL.revokeObjectURL(link.href);
  link.href = URL.createObjectURL(blob);
  link.download = name;
}

async function transcribeAudio(blob, name) {
  const status = $("#rec-status");
  if (live) return;
  setStatus(status, "Transcribing… long recordings take a while.");
  $("#rec-mic").disabled = true;
  busy(true);
  try {
    const fd = glossaryForm();
    fd.append("audio", blob, name);
    const data = await api("/api/transcribe", fd);
    clearReview();
    setRecording(blob, name);
    showResult(data);
    setStatus(status, R.words.length ? "" : "No speech was found in this recording.");
    if ($("#use-llm").checked && R.words.length) await runLLM();
  } catch (err) {
    setStatus(status, err.message, true);
  } finally {
    $("#rec-mic").disabled = false;
    busy(false);
  }
}

async function loadExample(example) {
  if (!$("#glossary").value.trim()) {
    $("#glossary").value = CONFIG.example_glossary.split(/,\s*/).join("\n");
    showGlossary();
  }
  try {
    const res = await fetch(example.url);
    if (!res.ok) throw new Error(`The server answered ${res.status}.`);
    await transcribeAudio(await res.blob(), example.file);
  } catch (err) {
    setStatus($("#rec-status"), `Could not load the example (${err.message}).`, true);
  }
}

$("#rec-delete").addEventListener("click", () => {
  if (!R || !confirm("Delete this recording, its transcript and your review changes?")) return;
  if (live) stopLive(true);
  R = null;
  recording = null;
  clearReview();
  translations.clear();
  const player = $("#rec-player");
  player.pause();
  if (player.src.startsWith("blob:")) URL.revokeObjectURL(player.src);
  player.removeAttribute("src");
  player.load();
  $("#rec-file").value = "";
  $("#rec-segments").replaceChildren();
  $("#review").replaceChildren();
  $("#rec-result").hidden = true;
  setStatus($("#rec-status"), "Recording deleted. The server keeps no copy of your audio.");
});

$("#rec-file").addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (file) transcribeAudio(file, file.name);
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
  try {
    data = await api("/api/live", glossaryForm());
  } catch (err) {
    await rec.stop();
    setStatus(status, err.message, true);
    return;
  }
  clearReview();
  translations.clear();
  recording = null;
  const player = $("#rec-player");
  player.pause();
  if (player.src.startsWith("blob:")) URL.revokeObjectURL(player.src);
  player.removeAttribute("src");
  player.load();
  live = { rec, sid: data.live.id, busy: false, cancelled: false };
  live.timer = setInterval(liveTick, 1000);
  live.clock = setInterval(() => { $("#rec-clock").textContent = `Recording ${clock(rec.seconds)}`; }, 200);
  const button = $("#rec-mic");
  button.textContent = "■ Stop";
  button.classList.add("recording");
  busy(true);
  showResult(data);
  setStatus(status, "Listening… the transcript grows while you speak.");
}

async function stopLive(cancel = false) {
  const session = live;
  if (!session) return;
  clearInterval(session.timer);
  clearInterval(session.clock);
  session.cancelled = cancel;
  const button = $("#rec-mic");
  button.textContent = "● Live";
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
    setStatus($("#rec-status"), R && R.words.length ? "" : "No speech was found in this recording.");
    live = null;
    renderAll();
    if ($("#use-llm").checked && R.words.length) await runLLM();
  } catch (err) {
    setStatus($("#rec-status"), err.message, true);
  } finally {
    live = null;
    button.disabled = false;
    busy(false);
  }
}

$("#rec-mic").addEventListener("click", () => (live ? stopLive() : startLive()));

// ---------- review state ----------
const applied = (m) => ["integrated", "accepted"].includes(matchState.get(m.id));
const deleted = (m) => matchState.get(m.id) === "deleted";
// Words hidden behind a glossary match that is written in, or deleted.
const covers = (m) => applied(m) || deleted(m);
const flagged = (w) => w.risk >= threshold;
const likelyWrong = (w) => w.risk >= Math.max(threshold, CONFIG.likely_wrong);

// A word the user deleted keeps an empty replacement in `choice`.
const isDeleted = (w) => choice.get(w.i) === "";
const llmApplied = (w) => llmFix.has(w.i) && llmFix.get(w.i).status === "applied" && choice.get(w.i) === llmFix.get(w.i).text;
const llmPending = (w) => llmFix.has(w.i) && llmFix.get(w.i).status === "pending" && !choice.has(w.i);
let selected = null;                // word index picked in the transcript (for the word bar)

// Change a word (null: back to what was heard); an LLM suggestion for it is then used or set aside.
function setWord(w, text) {
  if (text === null || text === w.text) choice.delete(w.i); else choice.set(w.i, text);
  const fix = llmFix.get(w.i);
  if (fix) fix.status = choice.has(w.i) && choice.get(w.i) === fix.text ? "applied" : "rejected";
  renderAll();
}

function coveredWords() {
  const covered = new Set();
  R.glossary_matches.filter(covers).forEach((m) => { for (let k = m.a_start; k < m.a_end; k++) covered.add(k); });
  return covered;
}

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

function wordNode(w) {
  const changed = choice.has(w.i);
  const gone = isDeleted(w);
  const replaced = changed && !gone;
  const fix = llmFix.get(w.i);
  let cls = "w";
  if (gone) cls += " deleted";
  else if (llmApplied(w)) cls += " llm";
  else if (replaced) cls += " replaced";
  else if (llmPending(w)) cls += " llm-pending";
  else if (flagged(w)) cls += likelyWrong(w) ? " risk-high" : " risk-mid";
  if (selected === w.i) cls += " selected";
  const title = gone ? "deleted · click to restore or replay"
    : llmApplied(w) ? `LLM fix (${fix.source}) · heard “${w.text}”`
    : replaced ? `heard “${w.text}”`
    : llmPending(w) ? `the LLM suggests “${fix.text || "(delete)"}” · error risk ${pct(w.risk)}`
    : `error risk ${pct(w.risk)} · confidence ${pct(w.confidence)}`;
  return el("span", {
    class: cls, title, text: replaced ? choice.get(w.i) : w.text,
    onclick: () => { selected = w.i; recReplay(w.start, w.end); renderTranscript(); },
  });
}

// The bar under the legend for the word last clicked in the transcript.
function renderWordBar() {
  const bar = $("#word-bar");
  const w = selected == null ? null : R.words[selected];
  if (!w) { bar.hidden = true; return; }
  const gone = isDeleted(w);
  const now = gone ? "(deleted)" : choice.get(w.i) ?? w.text;
  const set = (text) => setWord(w, text);
  const input = el("input", { type: "text", placeholder: "change to…", "aria-label": `Change ${w.text}` });
  bar.hidden = false;
  bar.replaceChildren(...[
    el("span", { class: "muted", text: `${clock(w.start)} · risk ${pct(w.risk)} · ` }),
    el("strong", { text: `“${now}”` }),
    w.text !== now && !gone ? el("span", { class: "muted", text: ` (heard “${w.text}”)` }) : null,
    el("button", { class: "small secondary", type: "button", text: "▶ Replay", onclick: () => recReplay(w.start, w.end, 0.6) }),
    gone
      ? el("button", { class: "small secondary", type: "button", text: "↺ Restore", onclick: () => set(null) })
      : el("button", { class: "small danger", type: "button", text: "🗑 Delete word", onclick: () => set("") }),
    el("form", { class: "custom", onsubmit: (e) => { e.preventDefault(); const t = input.value.trim(); if (t) set(t); } },
      [input, el("button", { class: "small secondary", type: "submit", text: "Use" })]),
    choice.has(w.i) && !gone ? el("button", { class: "small secondary", type: "button", text: "Undo change", onclick: () => set(null) }) : null,
    el("button", { class: "small secondary close", type: "button", text: "✕", title: "Close", onclick: () => { selected = null; renderTranscript(); } }),
  ].filter(Boolean));
}

function matchNode(m) {
  const state = matchState.get(m.id);
  if (state === "deleted") {
    return el("span", {
      class: "w deleted", title: "deleted · restore it in the Review list",
      text: m.standard_text || m.suggested_text, onclick: () => recReplay(m.start, m.end),
    });
  }
  if (!applied(m)) {
    // the heard words stay; pending matches are highlighted so they can be found
    if (state !== "pending") return null;
  }
  return el("span", {
    class: `g ${state}`, title: `glossary · predicted ${pct(m.prediction)} · heard “${m.standard_text}”`,
    text: applied(m) ? m.suggested_text : `[${m.suggested_text}?]`,
    onclick: () => recReplay(m.start, m.end),
  });
}

function renderTranscript() {
  if (!R) return;
  const lang = language();
  $("#rec-lang-head").textContent = lang ? lang.name : "";
  const rows = R.segments.map((seg) => {
    const nodes = [];
    for (const p of pieces(seg.first, seg.last)) {
      const n = p.kind === "word" ? wordNode(p.w) : matchNode(p.m);
      if (n) nodes.push(nodes.length ? " " : null, n);
    }
    const text = segmentText(seg);
    const tr = el("td", { class: "tr", dir: lang && lang.rtl ? "rtl" : "ltr", lang: lang ? lang.code : null });
    if (lang) {
      if (translations.has(text)) tr.textContent = translations.get(text);
      else if (!live) tr.classList.add("loading");
    }
    seg.text = text;
    return el("tr", {}, [
      el("td", {}, el("button", { class: "time", text: clock(seg.start), onclick: () => recReplay(seg.start, seg.end) })),
      el("td", { class: "en" }, nodes),
      tr,
    ]);
  });
  if (live && R.live && R.live.partial) {
    rows.push(el("tr", { class: "partial" }, [
      el("td", { class: "muted", text: clock(R.live.transcribed) }),
      el("td", { class: "en" }, [el("span", { class: "muted", text: "listening… " }), R.live.partial]),
      el("td"),
    ]));
  }
  $("#rec-segments").replaceChildren(...rows);
  renderWordBar();
  updateDownloads();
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
  }
  translating = false;
  renderTranscript();
}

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
  };
}

function updateDownloads() {
  const lang = language();
  const tr = (t) => (lang && translations.has(t) ? translations.get(t) : "");
  const txt = R.segments.map((s) => `[${clock(s.start)}] ${s.text}` + (tr(s.text) ? `\n${tr(s.text)}` : ""))
    .join("\n\n");
  const srt = R.segments.map((s, i) =>
    `${i + 1}\n${clock(s.start, true)} --> ${clock(s.end + 0.3, true)}\n${s.text}` +
    (tr(s.text) ? `\n${tr(s.text)}` : "") + "\n").join("\n");
  const json = JSON.stringify(exportJson(), null, 2);
  for (const [node, body, ext, type] of [[$("#rec-txt"), txt + "\n", "txt", "text/plain"], [$("#rec-srt"), srt, "srt", "text/plain"],
    [$("#rec-json"), json + "\n", "json", "application/json"]]) {
    if (node.href.startsWith("blob:")) URL.revokeObjectURL(node.href);
    node.href = URL.createObjectURL(new Blob([body], { type: `${type};charset=utf-8` }));
    node.download = `clearscribe-transcript.${ext}`;
  }
  $("#rec-wav").hidden = !recording;
}

function renderTerms() {
  const labels = { heard: "heard", integrated: "written in", suggested: "to review", not_heard: "not heard" };
  $("#terms").replaceChildren(...R.terms.map((t) => el("span", {
    class: `chip term ${t.status}`,
    text: `${t.term}: ${labels[t.status]}${t.prediction != null && t.status !== "heard" ? ` · ${pct(t.prediction)}` : ""}`,
  })));
  const box = $("#boosted-box");
  box.hidden = !R.boosted.length;
  $("#boosted").replaceChildren(...R.boosted.flatMap((w, k) => [k ? " " : null,
    w.diff ? el("mark", { text: w.text, title: "differs from the standard decode" }) : w.text]).filter((x) => x != null));
}

function renderStats() {
  const words = R.words.length;
  const nFlagged = R.words.filter(flagged).length;
  const edits = choice.size + [...matchState.entries()].filter(([id, s]) => {
    const m = R.glossary_matches.find((x) => x.id === id);
    return m && s !== m.status;
  }).length;
  const rtf = R.timing.real_time_factor;
  const parts = [`${clock(R.duration)} of audio`, `${words} words`, `${nFlagged} flagged`, `${edits} edits`,
    `${R.segments.length} segments`];
  if (rtf != null) parts.push(`processed at ${rtf.toFixed(2)}× real time`);
  if (R.live && live) parts.push(`${R.live.segments} live segments, ${clock(R.live.transcribed)} transcribed`);
  $("#rec-stats").textContent = parts.join(" · ");
  $("#rec-timing").textContent = live ? "live" : "";
}

function matchItem(m) {
  const state = matchState.get(m.id);
  const set = (s) => () => { matchState.set(m.id, s); renderAll(); };
  const buttons = state === "deleted"
    ? [el("button", { class: "small secondary", text: "↺ Restore", onclick: set(m.status) })]
    : applied(m)
    ? [el("button", { class: "small secondary", text: "Use heard words", onclick: set("rejected") })]
    : [el("button", { class: "small", text: `Use “${m.suggested_text}”`, onclick: set("accepted") }),
       state === "pending" ? el("button", { class: "small secondary", text: "Keep heard words", onclick: set("rejected") }) : null];
  if (state !== "deleted") {
    buttons.push(el("button", { class: "small danger", text: "🗑 Delete", title: "Remove these words from the transcript",
      onclick: set("deleted") }));
  }
  return el("li", { class: `item glossary ${state}` }, [
    el("div", { class: "row" }, [
      el("span", { class: "kind", text: (m.kind === "spot" ? "Glossary (spotted)" : "Glossary") + " · " +
        ({ integrated: "written in", accepted: "accepted", rejected: "not used", deleted: "deleted" }[state] || "to review") }),
      el("span", { class: "muted", text: `${clock(m.start)} · model prediction ${pct(m.prediction)}` }),
    ]),
    el("p", { class: "change" }, state === "deleted"
      ? [el("span", { class: "old", text: m.standard_text || m.suggested_text }), " → ", el("span", { class: "new", text: "(deleted)" })]
      : [el("span", { class: "old", text: m.standard_text || "(nothing heard)" }), " → ",
         el("span", { class: "new", text: m.suggested_text })]),
    el("div", { class: "actions" }, [
      el("button", { class: "small secondary", text: "▶ Replay", onclick: () => recReplay(m.replay_start + 0.75, m.replay_end - 0.75) }),
      ...buttons.filter(Boolean),
    ]),
  ]);
}

// A glossary term that changes several heard words: one row per word, plus whole-term buttons.
function groupItem(parts) {
  const first = parts[0];
  const [heard, term] = first.group_text;
  const setAll = (s) => () => { parts.forEach((m) => matchState.set(m.id, s)); renderAll(); };
  const allApplied = parts.every(applied);
  const noneApplied = !parts.some(applied);
  const rows = parts.map((m) => {
    const on = applied(m);
    const state = matchState.get(m.id);
    return el("div", { class: `part ${on ? "on" : "off"}` }, [
      el("span", { class: "old", text: m.standard_text || "(nothing heard)" }), " → ",
      el("span", { class: "new", text: m.suggested_text }),
      el("button", { class: "small secondary", text: "▶", title: "Replay this word", onclick: () => recReplay(m.start, m.end, 0.4) }),
      el("button", { class: `small ${on ? "secondary" : ""}`, text: on ? "Undo" : "Use",
        onclick: () => { matchState.set(m.id, on ? "rejected" : "accepted"); renderAll(); } }),
      el("span", { class: "muted", text: state === "pending" ? "to review" : on ? "written in" : "not used" }),
    ]);
  });
  return el("li", { class: `item glossary group ${allApplied ? "accepted" : noneApplied && parts.some((m) => matchState.get(m.id) === "pending") ? "pending" : "rejected"}` }, [
    el("div", { class: "row" }, [
      el("span", { class: "kind", text: `Glossary · ${parts.length} words` }),
      el("span", { class: "muted", text: `${clock(first.start)} · model prediction ${pct(first.prediction)}` }),
    ]),
    el("p", { class: "change" }, [el("span", { class: "old", text: heard }), " → ", el("span", { class: "new", text: term })]),
    el("div", { class: "parts" }, rows),
    el("div", { class: "actions" }, [
      el("button", { class: "small secondary", text: "▶ Replay", onclick: () => recReplay(first.replay_start + 0.75, parts[parts.length - 1].replay_end - 0.75) }),
      allApplied ? null : el("button", { class: "small", text: `Use “${term}”`, onclick: setAll("accepted") }),
      noneApplied && !parts.some((m) => matchState.get(m.id) === "pending") ? null
        : el("button", { class: "small secondary", text: "Keep heard words", onclick: setAll("rejected") }),
    ].filter(Boolean)),
  ]);
}

function wordItem(w) {
  const current = choice.get(w.i);
  const changed = choice.has(w.i);
  const gone = isDeleted(w);
  const fix = llmFix.get(w.i);
  const pick = (text) => () => setWord(w, text);
  const custom = el("input", { type: "text", placeholder: "type a word", "aria-label": `Replacement for ${w.text}` });
  const options = (w.alternatives || []).filter((a) => !fix || a.text.toLowerCase() !== fix.text.toLowerCase()).map((a) => el("button", {
    class: `option ${a.source}${current === a.text ? " on" : ""}`,
    title: `${a.source === "glossary" ? "from your glossary" : "the model's other reading"} · predicted ${pct(a.prediction)}`,
    onclick: pick(a.text),
  }, [a.text, el("small", { text: ` ${pct(a.prediction)}` })]));
  if (fix && fix.text) {
    options.unshift(el("button", {
      class: `option llm${current === fix.text ? " on" : ""}`, title: `suggested by the LLM (${fix.source})`, onclick: pick(fix.text),
    }, [`✦ ${fix.text}`, el("small", { text: " LLM" })]));
  }
  let kind;
  if (gone) kind = "Word · deleted";
  else if (llmApplied(w)) kind = "LLM fix · applied";
  else if (changed) kind = flagged(w) ? "Flagged word · changed" : "Your edit";
  else if (llmPending(w)) kind = `LLM suggestion · ${fix.text ? `“${fix.text}”` : "delete"}`;
  else kind = likelyWrong(w) ? "Likely wrong" : "Check this word";
  const severity = !changed && flagged(w) ? (likelyWrong(w) ? " risk-high" : " risk-mid") : "";
  return el("li", { class: `item flagged${changed ? " done" : ""}${llmPending(w) ? " llm" : ""}${severity}` }, [
    el("div", { class: "row" }, [
      el("span", { class: "kind", text: kind }),
      el("span", { class: "muted", text: `${clock(w.start)} · error risk ${pct(w.risk)}` }),
    ]),
    el("p", { class: "change" }, changed
      ? [el("span", { class: "old", text: w.text }), " → ", el("span", { class: `new${llmApplied(w) ? " llm" : ""}`, text: gone ? "(deleted)" : current })]
      : [el("span", { class: "new", text: w.text })]),
    el("div", { class: "actions" }, [
      el("button", { class: "small secondary", text: "▶ Replay", onclick: () => recReplay(w.start, w.end, 0.6) }),
      el("button", { class: `option keep${changed ? "" : " on"}`, text: `keep “${w.text}”`, onclick: pick(null) }),
      ...options,
      el("button", { class: `option danger${gone ? " on" : ""}`, text: "🗑 delete", title: "Remove this word from the transcript",
        onclick: pick("") }),
      el("form", { class: "custom", onsubmit: (e) => { e.preventDefault(); const t = custom.value.trim(); if (t) pick(t)(); } },
        [custom, el("button", { class: "small secondary", type: "submit", text: "Use" })]),
    ]),
  ]);
}

function renderReview() {
  const items = [];
  const groups = new Map();
  for (const m of R.glossary_matches) {
    if (m.group) {
      if (!groups.has(m.group)) groups.set(m.group, []);
      groups.get(m.group).push(m);
    } else {
      items.push({ start: m.start, node: matchItem(m) });
    }
  }
  for (const parts of groups.values()) items.push({ start: parts[0].start, node: groupItem(parts) });
  const covered = coveredWords();
  for (const w of R.words.filter((x) => (flagged(x) || choice.has(x.i) || llmFix.has(x.i)) && !covered.has(x.i))) {
    items.push({ start: w.start, node: wordItem(w) });
  }
  items.sort((a, b) => a.start - b.start);
  $("#review").replaceChildren(...(items.length ? items.map((x) => x.node)
    : [el("li", { class: "empty", text: live ? "Nothing to review yet." : "Nothing to review: every word was clear." })]));
  const open = R.glossary_matches.filter((m) => matchState.get(m.id) === "pending").length +
    R.words.filter((w) => !covered.has(w.i) && !choice.has(w.i) && (llmPending(w) || (flagged(w) && !llmFix.has(w.i)))).length;
  $("#review-count").textContent = open ? `${open} open` : "done";
  $("#review-count").classList.toggle("done", !open);
  $("#llm-run").hidden = !CONFIG.llm.enabled || !!live || !R.words.length;
}

function renderAll() {
  renderTerms();
  renderStats();
  renderReview();
  renderTranscript();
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

async function runLLM() {
  const status = $("#llm-status");
  const button = $("#llm-run");
  button.disabled = true;
  status.textContent = "Asking the LLM about the flagged words…";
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
    status.textContent = `${data.asked} flagged word${data.asked === 1 ? "" : "s"} asked · ` +
      `${n} suggestion${n === 1 ? "" : "s"} (purple) · ${data.status}`;
    renderAll();
  } catch (err) {
    status.textContent = `LLM correction failed: ${err.message}`;
  } finally {
    button.disabled = false;
  }
}

$("#llm-run").addEventListener("click", () => { if (R) runLLM(); });

// ---------- start ----------
fetch("/api/config").then((r) => r.json()).then((cfg) => { CONFIG = cfg; applyConfig(); showGlossary(); })
  .catch(() => setStatus($("#rec-status"), "Could not reach the ClearScribe server.", true));
