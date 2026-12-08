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

// ---------- tabs and language ----------
document.querySelectorAll(".tab").forEach((tab) => tab.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((t) => {
    t.classList.toggle("active", t === tab);
    t.setAttribute("aria-selected", String(t === tab));
  });
  document.querySelectorAll(".panel").forEach((p) => { p.hidden = p.id !== `tab-${tab.dataset.tab}`; });
}));

function applyConfig() {
  $("#model-name").textContent = `Speech model: ${CONFIG.asr_model}`;
  $("#lang").replaceChildren(
    el("option", { value: "en", text: "— (English only)" }),
    ...CONFIG.languages.map((l) => el("option", { value: l.code, text: `${l.name} · ${l.native}` })));
  $("#lang").value = CONFIG.default_language;
  $("#rec-file").accept = `${CONFIG.accept},audio/*`;
  $("#lang").addEventListener("change", () => {
    translations.clear();
    if (R) renderTranscript();
    updateMeaning();
  });
  const levels = [...new Set(CONFIG.practice.map((p) => p.level))];
  $("#level").replaceChildren(...levels.map((l) => el("option", { value: l, text: l })));
  $("#level").addEventListener("change", showSentences);
  showSentences();
}

// ================= Record mode =================
let R = null;                       // transcription result
const matchState = new Map();       // glossary match id -> "integrated" | "pending" | "accepted" | "rejected"
const choice = new Map();           // word index -> replacement text chosen by the user
const translations = new Map();     // English sentence -> translation (for the selected language)
const recReplay = replayer($("#rec-player"));
const recMode = { rec: null, timer: null };

$("#glossary").addEventListener("input", () => {
  const n = new Set($("#glossary").value.split(/[\n,;]+/).map((t) => t.trim().toLowerCase()).filter(Boolean)).size;
  $("#term-count").textContent = n;
  $("#term-count").parentElement.classList.toggle("error", n > CONFIG.max_terms);
});

async function transcribeAudio(blob, name) {
  const status = $("#rec-status");
  setStatus(status, "Transcribing… long recordings take a while.");
  $("#rec-mic").disabled = true;
  $("#rec-file").disabled = true;
  try {
    const fd = new FormData();
    fd.append("audio", blob, name);
    fd.append("glossary", $("#glossary").value);
    R = await api("/api/transcribe", fd);
    matchState.clear();
    choice.clear();
    R.glossary_matches.forEach((m) => matchState.set(m.id, m.status));
    $("#rec-player").src = URL.createObjectURL(blob);
    $("#rec-timing").textContent = `${clock(R.duration)} of audio · ready in ` +
      `${(R.timing.scoring_seconds + R.timing.decoding_seconds + R.timing.review_seconds).toFixed(1)} s`;
    $("#rec-result").hidden = false;
    renderAll();
    setStatus(status, R.words.length ? "" : "No speech was found in this recording.");
  } catch (err) {
    setStatus(status, err.message, true);
  } finally {
    $("#rec-mic").disabled = false;
    $("#rec-file").disabled = false;
  }
}

$("#rec-file").addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (file) transcribeAudio(file, file.name);
});

$("#rec-mic").addEventListener("click", async () => {
  const button = $("#rec-mic");
  if (recMode.rec) {
    const rec = recMode.rec;
    recMode.rec = null;
    clearInterval(recMode.timer);
    await rec.stop();
    button.textContent = "● Record";
    button.classList.remove("recording");
    $("#rec-clock").textContent = "";
    transcribeAudio(rec.wav(), "recording.wav");
    return;
  }
  const rec = new Recorder();
  try { await rec.start(); } catch (err) { setStatus($("#rec-status"), micError(err), true); return; }
  recMode.rec = rec;
  button.textContent = "■ Stop";
  button.classList.add("recording");
  setStatus($("#rec-status"), "");
  recMode.timer = setInterval(() => { $("#rec-clock").textContent = `Recording ${clock(rec.seconds)}`; }, 200);
});

const applied = (m) => ["integrated", "accepted"].includes(matchState.get(m.id));

// The transcript as pieces (plain words and glossary matches, in word order) for one segment.
function pieces(first, last) {
  const covered = new Set();
  R.glossary_matches.filter(applied).forEach((m) => { for (let k = m.a_start; k < m.a_end; k++) covered.add(k); });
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
  const replaced = choice.has(w.i);
  return el("span", {
    class: `w${w.flagged && !replaced ? " flagged" : ""}${replaced ? " replaced" : ""}`,
    title: replaced ? `heard “${w.text}”` : `confidence ${pct(w.confidence)}`,
    text: replaced ? choice.get(w.i) : w.text,
    onclick: () => recReplay(w.start, w.end),
  });
}

function matchNode(m) {
  const state = matchState.get(m.id);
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
      else tr.classList.add("loading");
    }
    seg.text = text;
    return el("tr", {}, [
      el("td", {}, el("button", { class: "time", text: clock(seg.start), onclick: () => recReplay(seg.start, seg.end) })),
      el("td", { class: "en" }, nodes),
      tr,
    ]);
  });
  $("#rec-segments").replaceChildren(...rows);
  updateDownloads();
  translateMissing();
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

function updateDownloads() {
  const lang = language();
  const tr = (t) => (lang && translations.has(t) ? translations.get(t) : "");
  const txt = R.segments.map((s) => `[${clock(s.start)}] ${s.text}` + (tr(s.text) ? `\n${tr(s.text)}` : ""))
    .join("\n\n");
  const srt = R.segments.map((s, i) =>
    `${i + 1}\n${clock(s.start, true)} --> ${clock(s.end + 0.3, true)}\n${s.text}` +
    (tr(s.text) ? `\n${tr(s.text)}` : "") + "\n").join("\n");
  for (const [node, body, ext] of [[$("#rec-txt"), txt + "\n", "txt"], [$("#rec-srt"), srt, "srt"]]) {
    if (node.href.startsWith("blob:")) URL.revokeObjectURL(node.href);
    node.href = URL.createObjectURL(new Blob([body], { type: "text/plain;charset=utf-8" }));
    node.download = `speechnova-transcript.${ext}`;
  }
}

function renderTerms() {
  const labels = { heard: "heard", integrated: "written in", suggested: "to review", not_heard: "not heard" };
  $("#terms").replaceChildren(...R.terms.map((t) => el("span", {
    class: `chip term ${t.status}`,
    text: `${t.term}: ${labels[t.status]}${t.prediction != null && t.status !== "heard" ? ` · ${pct(t.prediction)}` : ""}`,
  })));
}

function renderReview() {
  const items = [];
  for (const m of R.glossary_matches) {
    const state = matchState.get(m.id);
    const set = (s) => () => { matchState.set(m.id, s); renderAll(); };
    const buttons = applied(m)
      ? [el("button", { class: "small secondary", text: "Use heard words", onclick: set("rejected") })]
      : [el("button", { class: "small", text: `Use “${m.suggested_text}”`, onclick: set("accepted") }),
         state === "pending" ? el("button", { class: "small secondary", text: "Keep heard words", onclick: set("rejected") }) : null];
    items.push({ start: m.start, node: el("li", { class: `item glossary ${state}` }, [
      el("div", { class: "row" }, [
        el("span", { class: "kind", text: state === "integrated" ? "Glossary · written in"
          : state === "accepted" ? "Glossary · accepted" : state === "rejected" ? "Glossary · not used" : "Glossary · to review" }),
        el("span", { class: "muted", text: `${clock(m.start)} · model prediction ${pct(m.prediction)}` }),
      ]),
      el("p", { class: "change" }, [
        el("span", { class: "old", text: m.standard_text || "(nothing heard)" }), " → ",
        el("span", { class: "new", text: m.suggested_text }),
      ]),
      el("div", { class: "actions" }, [
        el("button", { class: "small secondary", text: "▶ Replay", onclick: () => recReplay(m.replay_start + 0.75, m.replay_end - 0.75) }),
        ...buttons,
      ]),
    ]) });
  }
  const covered = new Set();
  R.glossary_matches.filter(applied).forEach((m) => { for (let k = m.a_start; k < m.a_end; k++) covered.add(k); });
  for (const w of R.words.filter((x) => x.flagged && !covered.has(x.i))) {
    const current = choice.get(w.i);
    const pick = (text) => () => { if (text === null || text === w.text) choice.delete(w.i); else choice.set(w.i, text); renderAll(); };
    const custom = el("input", { type: "text", placeholder: "type a word", "aria-label": `Replacement for ${w.text}` });
    const options = w.alternatives.map((a) => el("button", {
      class: `option ${a.source}${current === a.text ? " on" : ""}`,
      title: `${a.source === "glossary" ? "from your glossary" : "the model's other reading"} · predicted ${pct(a.prediction)}`,
      onclick: pick(a.text),
    }, [a.text, el("small", { text: ` ${pct(a.prediction)}` })]));
    items.push({ start: w.start, node: el("li", { class: `item flagged${current ? " done" : ""}` }, [
      el("div", { class: "row" }, [
        el("span", { class: "kind", text: current ? "Unsure word · changed" : "Unsure word" }),
        el("span", { class: "muted", text: `${clock(w.start)} · confidence ${pct(w.confidence)}` }),
      ]),
      el("p", { class: "change" }, current
        ? [el("span", { class: "old", text: w.text }), " → ", el("span", { class: "new", text: current })]
        : [el("span", { class: "new", text: w.text })]),
      el("div", { class: "actions" }, [
        el("button", { class: "small secondary", text: "▶ Replay", onclick: () => recReplay(w.start, w.end, 0.6) }),
        el("button", { class: `option keep${current ? "" : " on"}`, text: `keep “${w.text}”`, onclick: pick(null) }),
        ...options,
        el("form", { class: "custom", onsubmit: (e) => { e.preventDefault(); const t = custom.value.trim(); if (t) pick(t)(); } },
          [custom, el("button", { class: "small secondary", type: "submit", text: "Use" })]),
      ]),
    ]) });
  }
  items.sort((a, b) => a.start - b.start);
  $("#review").replaceChildren(...(items.length ? items.map((x) => x.node)
    : [el("li", { class: "empty", text: "Nothing to review: every word was clear." })]));
  const open = R.glossary_matches.filter((m) => matchState.get(m.id) === "pending").length +
    R.words.filter((w) => w.flagged && !choice.has(w.i) && !covered.has(w.i)).length;
  $("#review-count").textContent = open ? `${open} open` : "done";
  $("#review-count").classList.toggle("done", !open);
}

function renderAll() {
  renderTerms();
  renderReview();
  renderTranscript();
}

// ================= Learning mode =================
const learn = { rec: null };
const learnReplay = replayer($("#learn-player"));
const ttsPlayer = $("#tts");

async function speakEnglish(text) {
  const { url } = await api("/api/speak", { text });
  ttsPlayer.src = url;
  ttsPlayer.play().catch(() => {});
}

function showSentences() {
  const level = $("#level").value;
  const items = CONFIG.practice.filter((p) => p.level === level);
  $("#sentences").replaceChildren(...items.map((p) => el("button", {
    type: "button", class: "chip", text: p.text, onclick: () => setTarget(p.text),
  })));
  setTarget(items[0].text);
}

function setTarget(text) {
  $("#target").value = text;
  document.querySelectorAll("#sentences .chip").forEach((c) => c.classList.toggle("on", c.textContent === text));
  updateMeaning();
}

let meaningSeq = 0;
async function updateMeaning() {
  const text = $("#target").value.trim();
  const node = $("#meaning");
  const seq = ++meaningSeq;
  node.textContent = "";
  const lang = language();
  if (!text || !lang) return;
  try {
    const data = await api("/api/translate", { lang: lang.code, texts: [text] });
    if (seq !== meaningSeq) return;
    node.dir = lang.rtl ? "rtl" : "ltr";
    node.textContent = `${lang.name}: ${data.translations[0]}`;
  } catch { /* the meaning is a nice-to-have */ }
}

let targetTimer = null;
$("#target").addEventListener("input", () => {
  document.querySelectorAll("#sentences .chip").forEach((c) => c.classList.remove("on"));
  clearTimeout(targetTimer);
  targetTimer = setTimeout(updateMeaning, 700);
});

$("#listen").addEventListener("click", async () => {
  const text = $("#target").value.trim();
  if (!text) return;
  try { await speakEnglish(text); } catch (err) { setStatus($("#learn-status"), err.message, true); }
});

$("#learn-mic").addEventListener("click", async () => {
  const button = $("#learn-mic");
  const status = $("#learn-status");
  if (learn.rec) {
    const rec = learn.rec;
    learn.rec = null;
    await rec.stop();
    button.textContent = "🎙 Read it aloud";
    button.classList.remove("recording");
    button.disabled = true;
    setStatus(status, "Checking your pronunciation…");
    try {
      const blob = rec.wav();
      const fd = new FormData();
      fd.append("audio", blob, "practice.wav");
      fd.append("target", $("#target").value);
      fd.append("lang", $("#lang").value);
      const result = await api("/api/practice", fd);
      showAssessment(result, URL.createObjectURL(blob));
      setStatus(status, "");
    } catch (err) {
      setStatus(status, err.message, true);
    } finally {
      button.disabled = false;
    }
    return;
  }
  if (!$("#target").value.trim()) { setStatus(status, "Choose or type a sentence first.", true); return; }
  const rec = new Recorder();
  try { await rec.start(); } catch (err) { setStatus(status, micError(err), true); return; }
  learn.rec = rec;
  button.textContent = "■ Done";
  button.classList.add("recording");
  setStatus(status, "Read the sentence now, then press Done.");
});

function showAssessment(result, audioUrl) {
  $("#learn-result").hidden = false;
  $("#score-value").textContent = result.score;
  const score = $("#score");
  score.style.setProperty("--score", result.score);
  score.className = "score " + (result.score >= 80 ? "good" : result.score >= 50 ? "ok" : "low");
  $("#feedback").textContent = result.feedback;
  $("#heard").textContent = result.heard || "(nothing)";
  $("#learn-player").src = audioUrl;
  const clean = (w) => w.replace(/[^A-Za-z' ]/g, "");
  $("#learn-words").replaceChildren(...result.words.map((w) => el("span", { class: "word" }, [
    el("button", {
      type: "button", class: `tag ${w.status}`,
      title: w.start != null ? `you said “${w.heard}” · click to replay` : "not heard",
      text: w.word,
      onclick: () => (w.start != null ? learnReplay(w.start, w.end) : speakEnglish(clean(w.word)).catch(() => {})),
    }),
    w.status !== "correct" ? el("button", {
      type: "button", class: "say", title: `How “${clean(w.word)}” sounds`, text: "🔊",
      onclick: () => speakEnglish(clean(w.word)).catch(() => {}),
    }) : null,
  ])), ...result.extra.map((x) => el("button", {
    type: "button", class: "tag extra", title: "extra word · click to replay", text: `+${x.text}`,
    onclick: () => learnReplay(x.start, x.end),
  })));
}

// ---------- start ----------
fetch("/api/config").then((r) => r.json()).then((cfg) => { CONFIG = cfg; applyConfig(); })
  .catch(() => setStatus($("#rec-status"), "Could not reach the ClearScribe server.", true));
