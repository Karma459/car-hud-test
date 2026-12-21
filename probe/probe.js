// Car HUD phone probe. Measures what this phone can run; stores only numbers under one localStorage key.
const VERSION = "v0.32-probe.2";
const TRANSFORMERS = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js";
const TF_WASM = "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-backend-wasm@4.22.0/dist/";
const TF_SCRIPTS = [
  "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js",
  TF_WASM + "tf-backend-wasm.min.js",
  "https://cdn.jsdelivr.net/npm/@tensorflow-models/coco-ssd@2.2.3/dist/coco-ssd.min.js",
];
const KEY = "car-hud-probe";
const RUNS = 6;
const VEHICLES = new Set(["car", "truck", "bus"]);

// Candidate on-device models (Transformers.js / ONNX Runtime Web).
const HF = {
  dfine: { label: "D-FINE nano detector", kind: "detect", repo: "onnx-community/dfine_n_coco-ONNX", dtype: { webgpu: "fp16", wasm: "q8" }, noF16: "fp32" },
  clip: { label: "MobileCLIP S0 fingerprint", kind: "clip", repo: "Xenova/mobileclip_s0", dtype: { webgpu: "fp16", wasm: "q8" }, noF16: "fp32" },
  depth: { label: "Depth Anything V2 small", kind: "depth", repo: "onnx-community/depth-anything-v2-small", dtype: { webgpu: "q4f16", wasm: "q8" }, noF16: "q8" },
};
// [id, label, device, input size]. Each test runs in a fresh page load so memory from one model can't sink the next.
const TESTS = [
  ["coco-wasm", "COCO-SSD lite (today)", "wasm"],
  ["coco-webgl", "COCO-SSD lite (today)", "webgl"],
  ["dfine320-wasm", "D-FINE nano @320", "wasm", 320],
  ["dfine320-webgpu", "D-FINE nano @320", "webgpu", 320],
  ["dfine640-webgpu", "D-FINE nano @640", "webgpu", 640],
  ["clip-wasm", "MobileCLIP S0", "wasm"],
  ["clip-webgpu", "MobileCLIP S0", "webgpu"],
  ["depth266-wasm", "Depth Anything @266", "wasm", 266],
  ["depth266-webgpu", "Depth Anything @266", "webgpu", 266],
  ["depth518-webgpu", "Depth Anything @518", "webgpu", 518],
];
const PHOTO = "car-hud-probe-photo"; // sessionStorage: a 320x400 JPEG of the user's chosen photo; never uploaded
const DONE = ["ok", "failed", "crashed", "skipped"];
const finished = (id) => DONE.includes(report.tests[id]?.status);

const $ = (id) => document.getElementById(id);
const video = $("video");
let stream = null;
let busy = false;
const embeds = {};
let photo = null;

let report = read();
for (const t of Object.values(report.tests)) {
  if (t.status === "running") { t.status = "crashed"; t.note = "The page reloaded during this test (out of memory, or a WebGPU crash)."; }
}
save();

function fresh() { return { probe: VERSION, started: new Date().toISOString(), env: null, camera: null, motion: null, tests: {} }; }
function read() {
  try { const r = JSON.parse(localStorage.getItem(KEY)); if (r && r.tests && r.probe === VERSION) return r; } catch {}
  return fresh();
}
function save() { try { localStorage.setItem(KEY, JSON.stringify(report)); } catch {} render(); }
function status(text) { $("status").textContent = text; }
const msg = (e) => String(e?.message || e).slice(0, 300);

// ---------- environment ----------
function simd() {
  try {
    return WebAssembly.validate(new Uint8Array([0,97,115,109,1,0,0,0,1,5,1,96,0,1,123,3,2,1,0,10,10,1,8,0,65,0,253,15,253,98,11]));
  } catch { return false; }
}
function webgl() {
  try {
    const g = document.createElement("canvas").getContext("webgl2");
    if (!g) return null;
    const d = g.getExtension("WEBGL_debug_renderer_info");
    return { renderer: d ? g.getParameter(d.UNMASKED_RENDERER_WEBGL) : g.getParameter(g.RENDERER), maxTexture: g.getParameter(g.MAX_TEXTURE_SIZE) };
  } catch { return null; }
}
async function computeCheck(adapter) {
  const device = await adapter.requestDevice();
  try {
    const n = 1 << 20;
    const module = device.createShaderModule({ code: `@group(0) @binding(0) var<storage, read_write> a: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x < arrayLength(&a)) { a[id.x] = a[id.x] * 1.0001 + 1.0; }
}` });
    const pipe = device.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "main" } });
    const buf = device.createBuffer({ size: n * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(buf, 0, new Float32Array(n));
    const out = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const group = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: buf } }] });
    const t0 = performance.now();
    const enc = device.createCommandEncoder();
    for (let i = 0; i < 20; i++) {
      const p = enc.beginComputePass();
      p.setPipeline(pipe); p.setBindGroup(0, group); p.dispatchWorkgroups(n / 64); p.end();
    }
    enc.copyBufferToBuffer(buf, 0, out, 0, 16);
    device.queue.submit([enc.finish()]);
    await out.mapAsync(GPUMapMode.READ);
    const v = new Float32Array(out.getMappedRange().slice(0));
    out.unmap();
    return { ok: Math.abs(v[0] - 20.019) < 0.05, ms: Math.round(performance.now() - t0), value: +v[0].toFixed(3) };
  } finally { device.destroy(); }
}
async function gpu() {
  if (!navigator.gpu) return { available: false, reason: "navigator.gpu is missing" };
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) return { available: false, reason: "no adapter" };
    const info = adapter.info || {};
    const l = adapter.limits;
    const out = {
      available: true, vendor: info.vendor || "", architecture: info.architecture || "", description: info.description || "",
      features: [...adapter.features].sort(),
      limits: { maxBufferSize: l.maxBufferSize, maxStorageBufferBindingSize: l.maxStorageBufferBindingSize, maxComputeWorkgroupStorageSize: l.maxComputeWorkgroupStorageSize, maxComputeInvocationsPerWorkgroup: l.maxComputeInvocationsPerWorkgroup },
    };
    try { out.compute = await computeCheck(adapter); } catch (e) { out.compute = { ok: false, error: msg(e) }; }
    return out;
  } catch (e) { return { available: false, reason: msg(e) }; }
}
async function environment() {
  status("Checking the phone…");
  const env = {
    ua: navigator.userAgent, cores: navigator.hardwareConcurrency ?? null, memoryGB: navigator.deviceMemory ?? null,
    screen: `${screen.width}x${screen.height}@${devicePixelRatio}`,
    isolated: self.crossOriginIsolated === true, sharedMemory: typeof SharedArrayBuffer === "function", wasmSimd: simd(),
    api: {
      videoFrameCallback: "requestVideoFrameCallback" in HTMLVideoElement.prototype,
      videoFrame: typeof VideoFrame === "function", webCodecs: typeof VideoDecoder === "function",
      offscreenCanvas: typeof OffscreenCanvas === "function", imageCapture: typeof ImageCapture === "function",
      barcodeDetector: typeof BarcodeDetector === "function", textDetector: typeof TextDetector === "function",
      motionPermission: typeof DeviceMotionEvent !== "undefined" && typeof DeviceMotionEvent.requestPermission === "function",
      vibrate: typeof navigator.vibrate === "function", cacheStorage: "caches" in self, webnn: "ml" in navigator,
    },
    webgl2: webgl(),
    webgpu: await gpu(),
  };
  if (env.api.barcodeDetector) { try { env.barcodeFormats = await BarcodeDetector.getSupportedFormats(); } catch {} }
  try { const e = await navigator.storage?.estimate?.(); if (e) env.storageMB = { quota: Math.round(e.quota / 1e6), used: Math.round(e.usage / 1e6) }; } catch {}
  report.env = env;
  save();
}

// ---------- camera and motion ----------
function measureFps(ms) {
  return new Promise((done) => {
    if (!("requestVideoFrameCallback" in video)) return done(null);
    let first = null;
    const start = performance.now();
    const tick = (now, meta) => {
      first ??= { now, frames: meta.presentedFrames };
      if (performance.now() - start < ms) video.requestVideoFrameCallback(tick);
      else done(now > first.now ? +((meta.presentedFrames - first.frames) / ((now - first.now) / 1000)).toFixed(1) : null);
    };
    video.requestVideoFrameCallback(tick);
  });
}
async function startCamera() {
  if (!stream) {
    status("Starting the camera…");
    stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: { ideal: "environment" }, width: { ideal: 1920 }, height: { ideal: 1080 }, frameRate: { ideal: 60 } } });
    video.srcObject = stream;
    await video.play();
  }
}
async function still(track) {
  if (typeof ImageCapture !== "function") return null;
  try {
    const t0 = performance.now();
    const blob = await new ImageCapture(track).takePhoto();
    const ms = Math.round(performance.now() - t0);
    const bmp = await createImageBitmap(blob);
    const out = { width: bmp.width, height: bmp.height, ms, kb: Math.round(blob.size / 1024), streamAfter: track.readyState };
    bmp.close();
    return out;
  } catch (e) { return { error: msg(e) }; }
}
async function camera() {
  await startCamera();
  const track = stream.getVideoTracks()[0];
  const caps = track.getCapabilities?.() || {};
  const set = track.getSettings();
  status("Measuring camera frame rate…");
  report.camera = {
    settings: { width: set.width, height: set.height, frameRate: set.frameRate },
    max: { width: caps.width?.max ?? null, height: caps.height?.max ?? null, frameRate: caps.frameRate?.max ?? null },
    zoom: caps.zoom ? { min: caps.zoom.min, max: caps.zoom.max } : null, torch: !!caps.torch, focusModes: caps.focusMode || null,
    deliveredFps: await measureFps(3000),
  };
  try {
    status("Trying 60 fps…");
    await track.applyConstraints({ frameRate: { ideal: 60 } });
    report.camera.at60 = { asked: 60, set: track.getSettings().frameRate, deliveredFps: await measureFps(2500) };
    await track.applyConstraints({ frameRate: { ideal: 30 } });
  } catch (e) { report.camera.at60 = { error: msg(e) }; }
  status("Taking one full-resolution still…");
  report.camera.still = await still(track);
  save();
}
function stopCamera() {
  stream?.getTracks().forEach((t) => t.stop());
  stream = null; video.srcObject = null;
}
async function motion() {
  if (typeof DeviceMotionEvent === "undefined") { report.motion = { available: false }; save(); return; }
  let permission = "not needed";
  if (typeof DeviceMotionEvent.requestPermission === "function") {
    permission = await DeviceMotionEvent.requestPermission();
    if (permission !== "granted") { report.motion = { available: true, permission }; save(); return; }
  }
  const sample = await new Promise((done) => {
    let n = 0, interval = null, gyro = false;
    const on = (e) => { n++; interval = e.interval; gyro ||= e.rotationRate?.alpha != null; };
    addEventListener("devicemotion", on);
    setTimeout(() => {
      removeEventListener("devicemotion", on);
      done({ events: n, hz: +(n / 2).toFixed(1), intervalMs: interval == null ? null : +(interval < 1 ? interval * 1000 : interval).toFixed(1), gyro });
    }, 2000);
  });
  report.motion = { available: true, permission, ...sample };
  save();
}

// ---------- frames (same 320x400 crop the HUD detector uses) ----------
const frame = document.createElement("canvas");
frame.width = 320; frame.height = 400;
const fctx = frame.getContext("2d", { willReadFrequently: true });
function synthetic() {
  const g = fctx.createLinearGradient(0, 0, 320, 400);
  g.addColorStop(0, "#3a4a5a"); g.addColorStop(1, "#b8b8b0");
  fctx.fillStyle = g; fctx.fillRect(0, 0, 320, 400);
  fctx.fillStyle = "#8a2222"; fctx.fillRect(40, 205, 240, 80);
  fctx.fillStyle = "#6a1a1a"; fctx.fillRect(90, 170, 140, 40);
  fctx.fillStyle = "#111";
  for (const x of [95, 225]) { fctx.beginPath(); fctx.arc(x, 288, 26, 0, Math.PI * 2); fctx.fill(); }
  return "synthetic";
}
function loadPhoto() {
  const src = sessionStorage.getItem(PHOTO);
  if (!src) { photo = null; return Promise.resolve(); }
  return new Promise((ok) => { const img = new Image(); img.onload = () => { photo = img; ok(); }; img.onerror = () => { photo = null; ok(); }; img.src = src; });
}
async function pickPhoto(file) {
  const bmp = await createImageBitmap(file);
  const r = 320 / 400;
  let sw = bmp.width, sh = bmp.width / r;
  if (sh > bmp.height) { sh = bmp.height; sw = bmp.height * r; }
  const c = document.createElement("canvas");
  c.width = 320; c.height = 400;
  c.getContext("2d").drawImage(bmp, (bmp.width - sw) / 2, (bmp.height - sh) / 2, sw, sh, 0, 0, 320, 400);
  bmp.close();
  sessionStorage.setItem(PHOTO, c.toDataURL("image/jpeg", 0.9));
  await loadPhoto();
}
function grab() {
  if (photo) { fctx.drawImage(photo, 0, 0, 320, 400); return "photo"; }
  if (video.readyState >= 2 && video.videoWidth) {
    const vw = video.videoWidth, vh = video.videoHeight, r = 320 / 400;
    let sw = vw, sh = vw / r;
    if (sh > vh) { sh = vh; sw = vh * r; }
    fctx.drawImage(video, (vw - sw) / 2, (vh - sh) / 2, sw, sh, 0, 0, 320, 400);
    return "camera";
  }
  return synthetic();
}

// ---------- model loaders ----------
function loadScript(src) {
  return new Promise((ok, fail) => {
    const s = document.createElement("script");
    s.src = src; s.crossOrigin = "anonymous"; s.onload = ok; s.onerror = () => fail(Error("Could not load " + src));
    document.head.append(s);
  });
}
let tfReady = null;
async function coco(backend) {
  tfReady ??= (async () => { for (const s of TF_SCRIPTS) await loadScript(s); self.tf.wasm.setWasmPaths(TF_WASM); self.tf.wasm.setThreadsCount?.(1); })();
  await tfReady;
  const tf = self.tf;
  if (!await tf.setBackend(backend)) throw Error(backend + " backend unavailable");
  await tf.ready();
  const model = await self.cocoSsd.load({ base: "lite_mobilenet_v2" });
  return {
    dtype: "tfjs " + backend,
    step: (c) => model.detect(c, 20, 0.3),
    describe: (out) => ({ found: out.slice(0, 6).map((d) => `${d.class} ${d.score.toFixed(2)}`), vehicles: out.filter((d) => VEHICLES.has(d.class)).length }),
    dispose: () => model.dispose(),
  };
}
let T = null;
async function transformers() {
  if (!T) { T = await import(TRANSFORMERS); T.env.allowLocalModels = false; }
  return T;
}
function pickDtype(def, device) {
  if (device !== "webgpu") return def.dtype.wasm;
  return report.env?.webgpu?.features?.includes("shader-f16") ? def.dtype.webgpu : def.noF16;
}
async function hf(key, device, size) {
  const def = HF[key];
  const { pipeline, RawImage, AutoProcessor, CLIPVisionModelWithProjection } = await transformers();
  const dtype = pickDtype(def, device);
  if (def.kind === "clip") {
    const processor = await AutoProcessor.from_pretrained(def.repo);
    const model = await CLIPVisionModelWithProjection.from_pretrained(def.repo, { device, dtype });
    const embed = async (c) => { const { image_embeds } = await model(await processor(RawImage.fromCanvas(c))); return image_embeds.normalize().tolist()[0]; };
    return {
      dtype, step: embed,
      after: async () => { synthetic(); embeds[device] = await embed(frame); },
      describe: (v) => ({ dims: v.length }),
      dispose: () => model.dispose(),
    };
  }
  const task = def.kind === "detect" ? "object-detection" : "depth-estimation";
  const pipe = await pipeline(task, def.repo, { device, dtype });
  let sizeApplied = null;
  if (size) {
    const ip = pipe.processor?.image_processor ?? pipe.processor;
    if (ip && "size" in ip) { ip.size = { height: size, width: size }; sizeApplied = size; }
    else sizeApplied = "not applied";
  }
  return {
    dtype, sizeApplied,
    step: (c) => (def.kind === "detect" ? pipe(RawImage.fromCanvas(c), { threshold: 0.3 }) : pipe(RawImage.fromCanvas(c))),
    describe: (out) => def.kind === "detect"
      ? { found: out.slice(0, 6).map((d) => `${d.label} ${d.score.toFixed(2)}`), vehicles: out.filter((d) => VEHICLES.has(d.label)).length }
      : { depthMap: out?.depth ? `${out.depth.width}x${out.depth.height}` : null },
    dispose: () => pipe.dispose(),
  };
}
function cosine(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return +s.toFixed(4); }

// ---------- test runner ----------
async function runTest(id) {
  const [, label, device, size] = TESTS.find((t) => t[0] === id);
  if (device === "webgpu" && report.env && !report.env.webgpu?.available) {
    report.tests[id] = { name: label, device, status: "skipped", note: "No WebGPU on this phone." };
    return save();
  }
  const t = (report.tests[id] = { name: label, device, status: "running", at: new Date().toISOString() });
  save();
  let m = null;
  try {
    status(`${label} (${device}): loading…`);
    const t0 = performance.now();
    m = id.startsWith("coco") ? await coco(device) : await hf(id.split("-")[0].replace(/\d+$/, ""), device, size);
    t.dtype = m.dtype;
    if (m.sizeApplied != null) t.sizeApplied = m.sizeApplied;
    t.loadMs = Math.round(performance.now() - t0);
    status(`${label} (${device}): first run…`);
    let input = grab();
    let s = performance.now();
    let out = await m.step(frame);
    t.firstRunMs = Math.round(performance.now() - s);
    const times = [];
    for (let i = 0; i < RUNS; i++) {
      status(`${label} (${device}): run ${i + 1} of ${RUNS}`);
      input = grab();
      s = performance.now();
      out = await m.step(frame);
      times.push(performance.now() - s);
    }
    times.sort((a, b) => a - b);
    t.medianMs = Math.round(times[times.length >> 1]);
    t.bestMs = Math.round(times[0]);
    t.worstMs = Math.round(times[times.length - 1]);
    t.perSecond = +(1000 / t.medianMs).toFixed(1);
    t.input = input;
    Object.assign(t, m.describe(out));
    if (m.after) {
      await m.after();
      if (embeds.wasm && embeds.webgpu) report.clipAgreement = cosine(embeds.wasm, embeds.webgpu);
    }
    t.status = "ok";
  } catch (e) {
    t.status = "failed";
    t.error = msg(e);
  } finally {
    try { await m?.dispose(); } catch {}
  }
  save();
}
async function guard(work) {
  if (busy) return;
  busy = true;
  document.querySelectorAll("button:not(#copy)").forEach((b) => (b.disabled = true));
  try { if ((await work()) !== "reload") status("Done. Tap Copy report and paste it to Claude."); }
  catch (e) { status("Stopped: " + msg(e)); }
  finally { busy = false; document.querySelectorAll("button").forEach((b) => (b.disabled = false)); }
}
// One test per page load: run the next unfinished test, then reload so the next one starts with clean memory.
async function runAll() {
  report.continue = false;
  if (!report.env) {
    // Ask for motion and camera while the tap still counts as a user gesture.
    const asks = [motion().catch((e) => { report.motion = { error: msg(e) }; }), camera().catch((e) => { report.camera = { error: msg(e) }; })];
    await Promise.all(asks);
    save();
    await environment();
  } else if (!photo) {
    await startCamera().catch(() => {});
  }
  const next = TESTS.find(([id]) => !finished(id));
  if (!next) return;
  await runTest(next[0]);
  if (!TESTS.some(([id]) => !finished(id))) return;
  report.continue = true;
  save();
  status("Reloading for the next test…");
  setTimeout(() => location.reload(), 700);
  return "reload";
}
function labelRunButton() {
  const left = TESTS.filter(([id]) => !finished(id)).length;
  const b = $("run-all");
  if (!report.env || left === TESTS.length) b.textContent = "Run everything";
  else if (left) b.textContent = `Continue: ${TESTS.length - left + 1} of ${TESTS.length}${photo ? "" : " (tap each time)"}`;
  else b.textContent = "All tests done";
}

// ---------- report ----------
function cell(text, cls) { const td = document.createElement("td"); td.textContent = text; if (cls) td.className = cls; return td; }
function row(body, name, text, cls) { const tr = document.createElement("tr"); tr.append(cell(name), cell(text, cls)); body.append(tr); }
function render() {
  const body = $("summary").tBodies[0];
  if (!body) return;
  body.replaceChildren();
  const e = report.env;
  if (e) {
    const g = e.webgpu;
    row(body, "WebGPU", g?.available ? `yes · ${[g.vendor, g.architecture].filter(Boolean).join(" ") || "Apple GPU"} · f16 ${g.features.includes("shader-f16") ? "yes" : "no"}` : `no (${g?.reason || "unknown"})`, g?.available ? "ok" : "bad");
    if (g?.compute) row(body, "GPU compute check", g.compute.ok ? `passed · ${g.compute.ms} ms` : `failed ${g.compute.error || g.compute.value}`, g.compute.ok ? "ok" : "bad");
    row(body, "WASM SIMD / threads", `${e.wasmSimd ? "SIMD yes" : "SIMD no"} · threads ${e.isolated ? "yes" : "no"}`);
    row(body, "Barcode reader built in", e.api.barcodeDetector ? (e.barcodeFormats || []).join(", ") || "yes" : "no");
  }
  const c = report.camera;
  if (c) row(body, "Camera", c.error ? c.error : `${c.settings.width}x${c.settings.height} · ${c.deliveredFps ?? "?"} fps delivered · max ${c.max.frameRate ?? "?"} fps${c.zoom ? ` · zoom ${c.zoom.min}–${c.zoom.max}` : ""}`, c.error ? "bad" : "");
  if (c?.at60) row(body, "Camera at 60 fps", c.at60.error || `${c.at60.deliveredFps ?? "?"} fps delivered`, c.at60.deliveredFps > 45 ? "ok" : "warn");
  if (c?.still) row(body, "Full-res still", c.still.error || `${c.still.width}x${c.still.height} · ${c.still.ms} ms · ${c.still.kb} KB · stream ${c.still.streamAfter}`, c.still.error ? "bad" : "ok");
  row(body, "Test picture", photo ? "your car photo" : "live camera");
  const mo = report.motion;
  if (mo) row(body, "Motion sensors", mo.error ? mo.error : mo.permission && mo.permission !== "granted" && mo.permission !== "not needed" ? `permission ${mo.permission}` : mo.available ? `${mo.hz} Hz · gyro ${mo.gyro ? "yes" : "no"}` : "not available", mo.gyro ? "ok" : "warn");
  for (const [id, label, device] of TESTS) {
    const t = report.tests[id];
    if (!t) continue;
    const name = `${label} · ${device}`;
    if (t.status === "ok") {
      const extra = t.vehicles != null ? ` · ${t.vehicles} vehicle${t.vehicles === 1 ? "" : "s"}` : t.dims ? ` · ${t.dims}-d` : t.depthMap ? ` · ${t.depthMap}` : "";
      row(body, name, `${t.medianMs} ms (${t.perSecond}/s) · first ${t.firstRunMs} ms · load ${(t.loadMs / 1000).toFixed(1)} s${extra}${t.input === "synthetic" ? " · no camera" : ""}`, "ok");
    } else row(body, name, `${t.status}${t.error ? ": " + t.error : t.note ? ": " + t.note : ""}`, t.status === "running" ? "" : t.status === "skipped" ? "warn" : "bad");
  }
  if (report.clipAgreement != null) row(body, "Fingerprint WASM vs WebGPU", `${report.clipAgreement} (1.0 = identical)`, report.clipAgreement > 0.98 ? "ok" : "warn");
  $("report").textContent = JSON.stringify(report, null, 1);
  labelRunButton();
}

// ---------- wiring ----------
const holder = $("model-buttons");
for (const [id, label, device] of TESTS) {
  const b = document.createElement("button");
  b.type = "button";
  b.textContent = `${label.replace(/ \(today\)/, "")} · ${device}`;
  b.addEventListener("click", () => guard(async () => { if (!report.env) await environment(); await runTest(id); }));
  holder.append(b);
}
$("run-all").addEventListener("click", () => guard(runAll));
$("camera").addEventListener("click", () => guard(camera));
$("motion").addEventListener("click", () => guard(motion));
$("stop").addEventListener("click", stopCamera);
$("photo").addEventListener("change", (e) => {
  const f = e.target.files?.[0];
  if (f) pickPhoto(f).then(() => { status("Car photo set. Every test will use it."); render(); }).catch((err) => status("Could not use that photo: " + msg(err)));
});
$("no-photo").addEventListener("click", () => { sessionStorage.removeItem(PHOTO); photo = null; status("Using the live camera."); render(); });
$("clear").addEventListener("click", () => { report = fresh(); Object.keys(embeds).forEach((k) => delete embeds[k]); save(); status("Cleared."); });
$("copy").addEventListener("click", async () => {
  const text = JSON.stringify(report, null, 1);
  try { await navigator.clipboard.writeText(text); status("Report copied. Paste it to Claude."); }
  catch { getSelection().selectAllChildren($("report")); status("Copy blocked. The report is selected; use Copy from the menu."); }
});
loadPhoto().then(() => {
  render();
  // With a photo, keep going on its own; with the camera, the next test waits for a tap.
  if (report.continue && photo) setTimeout(() => guard(runAll), 800);
  else if (report.continue) status("Tap Continue for the next test.");
});
