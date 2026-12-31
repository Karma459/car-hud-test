// Gemma exam (v0.67): sends each exam photo to the HUD's own Worker (/identify, the same call Live ID makes),
// two passes, up to 3 at a time, and writes every answer into the exam folder (results.json) as it goes.
// The access code lives only in this page's memory.
"use strict";
const $ = id => document.getElementById(id);
const norm = s => String(s ?? "").toLowerCase().replace(/[^a-z0-9]/g, "");
const ALIAS = {mercedes: "mercedesbenz", chevy: "chevrolet", vw: "volkswagen"};
const AT_ONCE = 3;
// v0.67b: the second opinion already built into the Worker (no Worker change). It counts only if it answers within
// 1.5 s of Gemma, the same rule the phone uses, so "no answer in time" is part of the result.
const MODES = {gemma: {second: null, passes: [1, 2], file: "results.json"},
  scout: {second: "@cf/meta/llama-4-scout-17b-16e-instruct", passes: [1], file: "results-scout.json"},
  qwen: {second: "@cf/qwen/qwen3.8-27b", passes: [1], file: "results-qwen.json"}};
const mode = () => MODES[$("model").value];
let key = null, photos = new Map(), results = [], running = false, paused = false, dir = null, holdUntil = 0, stopped = false;
function log(line) { const el = $("log"); el.textContent += line + "\n"; el.scrollTop = el.scrollHeight; }
function sameModel(answer, truth) {   // loose match for the live tally only; the cloud scores properly
  const mk = ALIAS[norm(truth.make)] || norm(truth.make);
  if (norm(answer.make) !== mk) return false;
  const a = norm(answer.model), b = norm(truth.model);
  return !!a && !!b && (a === b || (a.length > 3 && b.length > 3 && (a.startsWith(b) || b.startsWith(a))));
}
function endpoint() {
  const url = new URL($("worker").value.trim()), code = $("code").value;
  if (url.protocol !== "https:" || !url.hostname.endsWith(".workers.dev") || url.search || url.hash || url.username)
    throw Error("Check the Worker address (https://….workers.dev).");
  if (code.length < 24 || code.length > 256) throw Error("Check the access code.");
  return {origin: url.origin, code};
}
function ready() { $("start").disabled = running || !key || photos.size === 0; }
function loaded() {
  log(key ? `Loaded ${photos.size} photos and the answer key (${key.length} entries)` + (results.length ? `; ${results.filter(r => r.outcome).length} answers already saved, Start continues from there.` : ".")
          : "answers.json is missing: choose the exam folder itself.");
  if (key) {
    const ours = key.filter(k => k.truth.gens.includes(k.ours_1look.gen)).length;
    $("o-right").textContent = `${ours} of ${key.length}`;
  }
  tally(); ready();
}
// Preferred: the folder itself (read the photos, write results.json next to them). Fallback: pick the files.
if (window.showDirectoryPicker) $("folder").addEventListener("click", async () => {
  try { dir = await window.showDirectoryPicker({id: "gemma-exam", mode: "readwrite", startIn: "desktop"}); } catch (e) { if (e?.name !== "AbortError") log(e.message); return; }
  photos = new Map(); key = null; results = [];
  for await (const [name, handle] of dir.entries()) {
    if (handle.kind !== "file") continue;
    if (name === "answers.json") key = JSON.parse(await (await handle.getFile()).text());
    else if (/^\d{3}\.jpg$/.test(name)) photos.set(name, handle);
  }
  $("folder-note").textContent = dir.name; await loadSaved(); loaded();
});
else { $("folder").hidden = true; $("fallback").hidden = false; }
async function loadSaved() {   // the answers already saved for the chosen AI, so Start resumes
  results = [];
  if (!dir) return;
  try { results = JSON.parse(await (await (await dir.getFileHandle(mode().file)).getFile()).text()).results || []; } catch {}
}
$("model").addEventListener("change", async () => { if (running) return; await loadSaved(); if (key) loaded(); });
$("files").addEventListener("change", async e => {
  photos = new Map(); key = null; dir = null;
  for (const f of e.target.files) {
    if (f.name === "answers.json") key = JSON.parse(await f.text());
    else if (/^\d{3}\.jpg$/.test(f.name)) photos.set(f.name, f);
  }
  loaded();
});
const fileOf = async h => h.getFile ? h.getFile() : h;
const dataUrl = file => new Promise((ok, no) => { const r = new FileReader(); r.onload = () => ok(r.result); r.onerror = no; r.readAsDataURL(file); });
const wait = ms => new Promise(r => setTimeout(r, ms));
const report = () => JSON.stringify({exam: "gemma-v1", ai: $("model").value, saved: new Date().toISOString(), results}, null, 1);   // no code, no address
let writing = Promise.resolve();
function persist() {   // the chosen AI's results file in the exam folder, rewritten after each answer (one write at a time)
  if (!dir) return;
  const file = mode().file;
  writing = writing.then(async () => {
    const w = await (await dir.getFileHandle(file, {create: true})).createWritable(); await w.write(report()); await w.close();
  }).catch(e => log("Could not write results.json: " + e.message));
}
async function ask(mode, image, second) {
  const t0 = performance.now();
  const res = await fetch(mode.origin + "/identify", {method: "POST", credentials: "omit", cache: "no-store", redirect: "error",
    referrerPolicy: "no-referrer", headers: {"Content-Type": "application/json", Authorization: "Bearer " + mode.code},
    body: JSON.stringify(second ? {image, second} : {image})});
  const body = await res.json().catch(() => ({}));
  return {status: res.status, body, ms: Math.round(performance.now() - t0)};
}
function tally() {
  if (!key) return;
  const first = results.filter(r => r.pass === 1 && r.outcome);
  const right = first.filter(r => r.outcome === "likely" && sameModel(r, key.find(k => k.photo === r.photo).truth)).length;
  $("asked").textContent = results.filter(r => r.outcome).length;
  $("g-right").textContent = first.length ? `${right} of ${first.length}` : "—";
  const pairs = key.map(k => [results.find(r => r.photo === k.photo && r.pass === 1 && r.outcome), results.find(r => r.photo === k.photo && r.pass === 2 && r.outcome)])
    .filter(([a, b]) => a && b);
  const changed = pairs.filter(([a, b]) => norm(a.make) + norm(a.model) !== norm(b.make) + norm(b.model)).length;
  $("g-flip").textContent = pairs.length ? `${changed} of ${pairs.length}` : "—";
  const seconds = first.filter(r => r.second !== undefined);
  const said = seconds.filter(r => r.second);
  const sRight = said.filter(r => sameModel(r.second, key.find(k => k.photo === r.photo).truth)).length;
  $("s-right").textContent = seconds.length ? `${sRight} of ${said.length}` : "—";
  $("s-none").textContent = seconds.length ? `${seconds.length - said.length} of ${seconds.length}` : "—";
  $("save").disabled = !results.length;
}
async function one(mode, k, pass) {
  const image = await dataUrl(await fileOf(photos.get(k.photo)));
  for (let tries = 0; !stopped; tries++) {
    while (paused || Date.now() < holdUntil) await wait(500);
    if (stopped) return;
    let reply;
    try { reply = await ask(mode, image, mode.second); } catch { reply = {status: 0, body: {}, ms: 0}; }
    if (reply.status === 200) {
      const b = reply.body;
      results = results.filter(r => !(r.photo === k.photo && r.pass === pass));
      results.push({photo: k.photo, pass, outcome: b.outcome, make: b.make ?? null, model: b.model ?? null, trim: b.trim ?? null,
        year_from: b.year_from ?? null, year_to: b.year_to ?? null, best_year: b.best_year ?? null, lookalike: b.lookalike ?? null, ms: reply.ms,
        ...(mode.second ? {second: b.second ? {ai: b.second.ai, make: b.second.make, model: b.second.model, year_from: b.second.year_from, year_to: b.second.year_to} : null} : {})});
      log(`${pass}/${k.photo}: ${b.outcome === "likely" ? `${b.make} ${b.model} ${b.year_from ?? ""}–${b.year_to ?? ""}` : b.outcome}` +
        (mode.second ? ` | ${b.second ? `${b.second.ai}: ${b.second.make} ${b.second.model}` : "second: no answer"}` : "") + `  (${reply.ms} ms)`);
      tally(); persist(); return;
    }
    if (reply.status === 401) { stopped = true; log("The Worker refused the access code. Check it and press Start again."); return; }
    if (reply.body?.reason === "quota") { stopped = true; log("The AI's free daily allowance is used up. Everything so far is saved; press Start tomorrow to finish."); return; }
    if (tries >= 5) { log(`${k.photo}: no answer after 6 tries, skipped for now.`); return; }
    if (reply.status === 429) { holdUntil = Math.max(holdUntil, Date.now() + 65000); log("Scan limit: everyone waits a minute…"); }
    else { log(`${k.photo}: no answer, retrying…`); await wait(8000); }
  }
}
$("start").addEventListener("click", async () => {
  let mode; try { mode = {...endpoint(), ...MODES[$("model").value]}; } catch (e) { log(e.message); return; }
  $("model").disabled = true;
  running = true; paused = false; stopped = false; ready(); $("pause").disabled = false;
  const todo = mode.passes.flatMap(pass => key.map(k => [k, pass])).filter(([k, pass]) => !results.some(r => r.photo === k.photo && r.pass === pass && r.outcome));
  log(`Started: ${todo.length} questions to go, ${AT_ONCE} at a time.`);
  await Promise.all(Array.from({length: AT_ONCE}, async () => {
    while (todo.length && !stopped) { const [k, pass] = todo.shift(); await one(mode, k, pass); }
  }));
  await writing;
  running = false; $("pause").disabled = true; $("model").disabled = false; ready(); tally();
  const left = mode.passes.flatMap(pass => key.map(k => [k, pass])).filter(([k, pass]) => !results.some(r => r.photo === k.photo && r.pass === pass && r.outcome)).length;
  log(left ? `Stopped with ${left} questions left. Press Start to continue.` : dir ? `Finished. ${mode.file} is in the exam folder; tell Doom it's done.` : "Finished. Press Save a copy and keep it in Documents.");
});
$("pause").addEventListener("click", () => { paused = !paused; $("pause").textContent = paused ? "Resume" : "Pause"; });
$("save").addEventListener("click", async () => {
  const text = report();
  try {
    const handle = await window.showSaveFilePicker({suggestedName: `gemma-exam-${$("model").value}.json`, startIn: "documents",
      types: [{description: "JSON", accept: {"application/json": [".json"]}}]});
    const w = await handle.createWritable(); await w.write(text); await w.close(); log("Saved a copy.");
  } catch (e) {
    if (e?.name === "AbortError") return;
    const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([text], {type: "application/json"}));
    a.download = `gemma-exam-${$("model").value}.json`; a.click(); log("Downloaded a copy to your Downloads folder.");
  }
});
