// Gemma exam (v0.67): sends each exam photo to the HUD's own Worker (/identify, the same call Live ID makes),
// one at a time, two passes, and saves every answer. The access code lives only in this page's memory.
"use strict";
const $ = id => document.getElementById(id);
const norm = s => String(s ?? "").toLowerCase().replace(/[^a-z0-9]/g, "");
const ALIAS = {mercedes: "mercedesbenz", chevy: "chevrolet", vw: "volkswagen"};
let key = null, photos = new Map(), results = [], running = false, paused = false;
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
$("files").addEventListener("change", async e => {
  photos = new Map(); key = null;
  for (const f of e.target.files) {
    if (f.name === "answers.json") key = JSON.parse(await f.text());
    else if (/^\d{3}\.jpg$/.test(f.name)) photos.set(f.name, f);
  }
  log(key ? `Loaded ${photos.size} photos and the answer key (${key.length} entries).` : "answers.json is missing: select every file in the exam folder.");
  if (key) {
    const ours = key.filter(k => k.ours_1look.gen !== undefined && k.truth.gens.includes(k.ours_1look.gen)).length;
    $("o-right").textContent = `${ours} of ${key.length}`;
  }
  ready();
});
const dataUrl = file => new Promise((ok, no) => { const r = new FileReader(); r.onload = () => ok(r.result); r.onerror = no; r.readAsDataURL(file); });
const wait = ms => new Promise(r => setTimeout(r, ms));
async function ask(mode, image) {
  const t0 = performance.now();
  const res = await fetch(mode.origin + "/identify", {method: "POST", credentials: "omit", cache: "no-store", redirect: "error",
    referrerPolicy: "no-referrer", headers: {"Content-Type": "application/json", Authorization: "Bearer " + mode.code},
    body: JSON.stringify({image})});
  const body = await res.json().catch(() => ({}));
  return {status: res.status, body, ms: Math.round(performance.now() - t0)};
}
function tally() {
  const first = results.filter(r => r.pass === 1 && r.outcome);
  const right = first.filter(r => r.outcome === "likely" && sameModel(r, key.find(k => k.photo === r.photo).truth)).length;
  $("asked").textContent = results.filter(r => r.outcome).length;
  $("g-right").textContent = first.length ? `${right} of ${first.length}` : "—";
  const flips = key.map(k => [results.find(r => r.photo === k.photo && r.pass === 1), results.find(r => r.photo === k.photo && r.pass === 2)])
    .filter(([a, b]) => a?.outcome && b?.outcome);
  const changed = flips.filter(([a, b]) => norm(a.make) + norm(a.model) !== norm(b.make) + norm(b.model)).length;
  $("g-flip").textContent = flips.length ? `${changed} of ${flips.length}` : "—";
  $("save").disabled = !results.length;
}
$("start").addEventListener("click", async () => {
  let mode; try { mode = endpoint(); } catch (e) { log(e.message); return; }
  running = true; paused = false; ready(); $("pause").disabled = false;
  log("Started. One photo at a time; about 3 to 6 seconds each.");
  outer: for (const pass of [1, 2]) for (const k of key) {
    if (results.some(r => r.photo === k.photo && r.pass === pass && r.outcome)) continue;
    while (paused) await wait(500);
    const image = await dataUrl(photos.get(k.photo));
    for (let tries = 0; ; tries++) {
      let reply;
      try { reply = await ask(mode, image); } catch { reply = {status: 0, body: {}, ms: 0}; }
      if (reply.status === 200) {
        const b = reply.body;
        results.push({photo: k.photo, pass, outcome: b.outcome, make: b.make ?? null, model: b.model ?? null, trim: b.trim ?? null,
          year_from: b.year_from ?? null, year_to: b.year_to ?? null, best_year: b.best_year ?? null, lookalike: b.lookalike ?? null, ms: reply.ms});
        log(`${pass}/${k.photo}: ${b.outcome === "likely" ? `${b.make} ${b.model} ${b.year_from ?? ""}–${b.year_to ?? ""}` : b.outcome}  (${reply.ms} ms)`);
        tally(); break;
      }
      if (reply.status === 401) { log("The Worker refused the access code. Check it and press Start again."); break outer; }
      if (reply.body?.reason === "quota") { log("The AI's free daily allowance is used up. Save what you have; the rest can run tomorrow."); break outer; }
      if (tries >= 5) { log(`${k.photo}: no answer after 6 tries, skipped.`); results.push({photo: k.photo, pass, outcome: null, error: reply.status}); break; }
      const pause = reply.status === 429 ? 65000 : 8000;
      log(`${k.photo}: ${reply.status === 429 ? "scan limit, waiting a minute" : "no answer, retrying"}…`); await wait(pause);
    }
    await wait(1500);
  }
  running = false; $("pause").disabled = true; ready(); tally();
  log("Finished. Press Save results and keep the file in Documents.");
});
$("pause").addEventListener("click", () => { paused = !paused; $("pause").textContent = paused ? "Resume" : "Pause"; });
$("save").addEventListener("click", async () => {
  const text = JSON.stringify({exam: "gemma-v1", saved: new Date().toISOString(), results}, null, 1);   // no code, no address
  try {
    const handle = await window.showSaveFilePicker({suggestedName: "gemma-exam-results.json", startIn: "documents",
      types: [{description: "JSON", accept: {"application/json": [".json"]}}]});
    const w = await handle.createWritable(); await w.write(text); await w.close(); log("Saved.");
  } catch (e) {
    if (e?.name === "AbortError") return;
    const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([text], {type: "application/json"}));
    a.download = "gemma-exam-results.json"; a.click(); log("Downloaded to your Downloads folder.");
  }
});
