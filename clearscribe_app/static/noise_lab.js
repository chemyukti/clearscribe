// Noise Lab: record or pick speech, mix in the Group 9 noise on the server, listen, then send the mix to ClearScribe.
"use strict";

const $ = (sel) => document.querySelector(sel);

function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null) continue;
    if (k === "class") node.className = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const c of [].concat(children)) if (c != null) node.append(c);
  return node;
}

function setStatus(node, text, isError = false) {
  node.textContent = text || "";
  node.classList.toggle("error", isError);
}

let OPTS = null;          // /api/noise/options
let speech = null;        // { blob, name }
let rec = null;           // the Recorder while recording
let heard = null;         // the last mix

// ---------- 1. speech ----------
function setSpeech(blob, name) {
  speech = blob ? { blob, name } : null;
  const player = $("#clean-player");
  if (player.src.startsWith("blob:")) URL.revokeObjectURL(player.src);
  player.hidden = !speech;
  if (speech) player.src = URL.createObjectURL(blob);
  else player.removeAttribute("src");
  $("#mix").disabled = !speech;
  setStatus($("#speech-status"), speech ? `Ready: ${name}` : "");
}

async function toggleRecord() {
  const button = $("#rec");
  if (rec) {
    const r = rec;
    rec = null;
    clearInterval(r.clock);
    await r.stop();
    button.replaceChildren(el("span", { class: "dot" }), " Record");
    button.classList.remove("recording");
    $("#rec-clock").textContent = "";
    if (r.seconds < 0.5) { setStatus($("#speech-status"), "The recording is too short.", true); return; }
    setSpeech(r.wav(), `recording (${r.seconds.toFixed(1)} s)`);
    return;
  }
  const r = new Recorder();
  try {
    await r.start();
  } catch (err) {
    setStatus($("#speech-status"), `No microphone: ${err.message || err.name}. Use an example or upload a file.`, true);
    return;
  }
  rec = r;
  button.replaceChildren(el("span", { class: "square" }), " Stop");
  button.classList.add("recording");
  r.clock = setInterval(() => {
    $("#rec-clock").textContent = `Recording ${r.seconds.toFixed(0)} / ${MAX_SECONDS} s`;
    if (r.seconds >= MAX_SECONDS) toggleRecord();
  }, 200);
}

$("#rec").addEventListener("click", toggleRecord);
$("#file").addEventListener("change", (e) => {
  const f = e.target.files[0];
  if (f) setSpeech(f, f.name);
});

async function useExample(ex) {
  try {
    const res = await fetch(ex.url);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    setSpeech(await res.blob(), ex.file);
  } catch (err) {
    setStatus($("#speech-status"), `Could not load the example (${err.message}).`, true);
  }
}

// ---------- 2. noise ----------
const ROLE = { training: ["chip-train", "used in training"], "test only": ["chip-test", "never seen in training"] };
const roleOf = (value) => (OPTS.noises.find((n) => n.value === value) || {}).role;

function fillSelect(sel, items, roles = false) {
  sel.replaceChildren(...items.map((o) => {
    const r = roles && roleOf(o.value);
    return el("option", { value: o.value, class: r ? (r === "training" ? "opt-train" : "opt-test") : null },
      o.label.replace(/^(Training|Test only) · /, ""));
  }));
}

function showRole(node, value) {
  const r = ROLE[roleOf(value)];
  node.className = r ? `role ${r[0]}` : "role";
  node.textContent = r ? r[1] : "";
}

function settings() {
  return {
    noise1: $("#noise1").value, esc1: $("#esc1").value, snr1: +$("#snr1").value,
    noise2: $("#noise2").value, esc2: $("#esc2").value, snr2: +$("#snr2").value,
    room: $("#room").value, phone: $("#phone").checked, seed: +$("#seed").value || 0,
  };
}

function refresh() {
  $("#esc1-row").hidden = $("#noise1").value !== "esc50";
  $("#esc2-row").hidden = $("#noise2").value !== "esc50";
  $("#snr2-row").hidden = $("#noise2").value === "none";
  $("#snr1-num").textContent = `${$("#snr1").value} dB`;
  $("#snr2-num").textContent = `${$("#snr2").value} dB`;
  showRole($("#role1"), $("#noise1").value);
  showRole($("#role2"), $("#noise2").value);
  const s = settings();
  document.querySelectorAll(".preset").forEach((b) => b.classList.toggle("on", samePreset(JSON.parse(b.dataset.p), s)));
}

function samePreset(p, s) {
  return (p.noise1 || "none") === s.noise1 && (p.noise1 !== "esc50" || (p.esc1 || "any") === s.esc1)
    && (p.snr1 ?? 10) === s.snr1 && (p.noise2 || "none") === s.noise2
    && ((p.noise2 || "none") === "none" || (p.snr2 ?? 15) === s.snr2)
    && (p.room || "none") === s.room && !!p.phone === s.phone;
}

function applyPreset(p) {
  $("#noise1").value = p.noise1 || "none";
  $("#esc1").value = p.esc1 || "any";
  $("#snr1").value = p.snr1 ?? 10;
  $("#noise2").value = p.noise2 || "none";
  $("#esc2").value = p.esc2 || "any";
  $("#snr2").value = p.snr2 ?? 15;
  $("#room").value = p.room || "none";
  $("#phone").checked = !!p.phone;
  if (p.noise2 || p.room || p.phone) $("details.more").open = true;
  refresh();
}

["#noise1", "#noise2", "#esc1", "#esc2", "#room", "#phone", "#seed"].forEach((id) => $(id).addEventListener("change", refresh));
["#snr1", "#snr2"].forEach((id) => $(id).addEventListener("input", refresh));

// ---------- 3. mix, listen, use ----------
async function mix() {
  if (!speech) return;
  const button = $("#mix");
  button.disabled = true;
  setStatus($("#mix-status"), "Mixing…");
  const fd = new FormData();
  fd.append("noise", JSON.stringify(settings()));
  fd.append("audio", speech.blob, /\.(wav|flac|mp3|ogg)$/i.test(speech.name) ? speech.name : "speech.wav");
  try {
    const res = await fetch("/api/noise/mix", { method: "POST", body: fd });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `The server answered ${res.status}.`);
    showResult(data.heard);
    setStatus($("#mix-status"), "");
    $("#step3").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (err) {
    setStatus($("#mix-status"), err.message, true);
  } finally {
    button.disabled = !speech;
  }
}
$("#mix").addEventListener("click", mix);

function showResult(h) {
  heard = h;
  $("#result-empty").hidden = true;
  $("#result").hidden = false;
  $("#snr").textContent = h.snr_db == null ? "–" : `${h.snr_db.toFixed(1)} dB`;
  $("#cond").textContent = h.condition;
  $("#notes").textContent = h.notes.length ? `Sources: ${h.notes.join("; ")}` : "";
  $("#p-clean").src = h.audio.clean;
  $("#p-noise").src = h.audio.noise;
  $("#p-mix").src = h.audio.mix;
  $("#to-main").href = `/?mix=${h.id}`;
  $("#download").href = h.audio.mix;
  $("#download").download = `noisy_mix_${h.condition.replace(/[^A-Za-z0-9]+/g, "_").replace(/^_|_$/g, "").slice(0, 60)}.wav`;
  $("#diff").hidden = true;
  $("#compare").disabled = false;
}

$("#compare").addEventListener("click", async () => {
  const out = $("#diff");
  $("#compare").disabled = true;
  out.hidden = false;
  out.replaceChildren(el("p", { class: "info" }, "Transcribing the clean and the noisy version…"));
  try {
    const res = await fetch(`/api/heard/${heard.id}/compare`, { method: "POST" });
    const d = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(d.error || `The server answered ${res.status}.`);
    const words = d.ops.flatMap((o) => (o.op === "equal" ? [el("span", {}, `${o.clean} `)] : [
      o.clean ? el("del", { title: "clean" }, o.clean) : "", o.noisy ? el("ins", { title: "with noise" }, o.noisy) : "", " "]));
    out.replaceChildren(
      el("div", { class: "changed" }, [el("span", { class: "big-num" }, `${d.changed_pct} %`),
        el("span", {}, ` of the words changed (${d.changed} of ${d.words}).`)]),
      el("p", { class: "info" }, "Struck through: the clean transcript. Underlined: what the model heard with the noise."),
      el("p", { class: "diff-text" }, words));
  } catch (err) {
    out.replaceChildren(el("p", { class: "md error" }, err.message));
    $("#compare").disabled = false;
  }
});

// ---------- help ----------
$("#help-open").addEventListener("click", () => $("#help").showModal());
$("#help").addEventListener("click", (e) => { if (e.target === $("#help")) $("#help").close(); });

// ---------- start ----------
Promise.all([fetch("/api/noise/options").then((r) => r.json()), fetch("/api/config").then((r) => r.json())])
  .then(([opts, cfg]) => {
    OPTS = opts;
    fillSelect($("#noise1"), opts.noises.filter((n) => n.value !== "none"), true);
    fillSelect($("#noise2"), opts.noises, true);
    fillSelect($("#esc1"), opts.esc50);
    fillSelect($("#esc2"), opts.esc50);
    fillSelect($("#room"), opts.rooms);
    $("#noise1").value = "pink";
    $("#presets").replaceChildren(...Object.entries(opts.presets).map(([name, p]) => {
      const role = roleOf(p.noise1) === "test only" || p.room === "test" ? "test" : "train";
      return el("button", { type: "button", class: `preset ${role}`, "data-p": JSON.stringify(p),
        title: role === "test" ? "Uses noise the model never heard in training" : "Uses noise the model was trained on",
        onclick: () => applyPreset(p) }, name);
    }).filter((b) => {   // presets whose noise this server has
      const p = JSON.parse(b.dataset.p);
      return [p.noise1, p.noise2].every((n) => !n || opts.noises.some((x) => x.value === n))
        && (!p.room || opts.rooms.some((x) => x.value === p.room));
    }));
    $("#examples").replaceChildren(...cfg.examples.map((ex) => el("button", {
      type: "button", class: "example", title: "LibriSpeech test-clean (CC BY 4.0)", onclick: () => useExample(ex),
    }, `▶ ${ex.label}`)));
    refresh();
  })
  .catch(() => setStatus($("#mix-status"), "Could not load the noise choices; reload the page.", true));
