// Runs one model test inside a throwaway frame. The probe page removes this frame afterwards,
// so the model's memory goes with it and the next test starts clean without a reload.
const TRANSFORMERS = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js";
const TF_WASM = "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-backend-wasm@4.22.0/dist/";
const TF_SCRIPTS = [
  "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js",
  TF_WASM + "tf-backend-wasm.min.js",
  "https://cdn.jsdelivr.net/npm/@tensorflow-models/coco-ssd@2.2.3/dist/coco-ssd.min.js",
];
const RUNS = 6;
const VEHICLES = new Set(["car", "truck", "bus"]);
const HF = {
  dfine: { kind: "detect", repo: "onnx-community/dfine_n_coco-ONNX", dtype: { webgpu: "fp16", wasm: "q8" }, noF16: "fp32" },
  clip: { kind: "clip", repo: "Xenova/mobileclip_s0", dtype: { webgpu: "fp16", wasm: "q8" }, noF16: "fp32" },
  depth: { kind: "depth", repo: "onnx-community/depth-anything-v2-small", dtype: { webgpu: "q4f16", wasm: "q8" }, noF16: "q8" },
};

const q = new URLSearchParams(location.search);
const model = q.get("m"), device = q.get("d"), size = Number(q.get("s")) || 0, f16 = q.get("f16") === "1";
const msg = (e) => String(e?.message || e).slice(0, 300);
const send = (data) => parent.postMessage(data, location.origin);
const status = (text) => send({ type: "status", text });
addEventListener("error", (e) => send({ type: "crash", text: "Error: " + msg(e.error || e.message) }));
addEventListener("unhandledrejection", (e) => send({ type: "crash", text: "Error: " + msg(e.reason) }));
status("started");

const frame = document.createElement("canvas");
frame.width = 320; frame.height = 400;
const fctx = frame.getContext("2d", { willReadFrequently: true });

// Ask the probe page for the current picture (camera frame or the chosen photo).
let waiting = null;
addEventListener("message", (e) => {
  if (e.origin !== location.origin || e.source !== parent || e.data?.type !== "frame") return;
  fctx.putImageData(e.data.image, 0, 0);
  waiting?.(e.data.input);
  waiting = null;
});
const nextFrame = () => new Promise((ok) => { waiting = ok; send({ type: "frame?" }); });

function synthetic() {
  const g = fctx.createLinearGradient(0, 0, 320, 400);
  g.addColorStop(0, "#3a4a5a"); g.addColorStop(1, "#b8b8b0");
  fctx.fillStyle = g; fctx.fillRect(0, 0, 320, 400);
  fctx.fillStyle = "#8a2222"; fctx.fillRect(40, 205, 240, 80);
  fctx.fillStyle = "#6a1a1a"; fctx.fillRect(90, 170, 140, 40);
  fctx.fillStyle = "#111";
  for (const x of [95, 225]) { fctx.beginPath(); fctx.arc(x, 288, 26, 0, Math.PI * 2); fctx.fill(); }
}

function loadScript(src) {
  return new Promise((ok, fail) => {
    const s = document.createElement("script");
    s.src = src; s.crossOrigin = "anonymous"; s.onload = ok; s.onerror = () => fail(Error("Could not load " + src));
    document.head.append(s);
  });
}
async function coco(backend) {
  for (const s of TF_SCRIPTS) await loadScript(s);
  const tf = self.tf;
  tf.wasm.setWasmPaths(TF_WASM);
  tf.wasm.setThreadsCount?.(1);
  if (!await tf.setBackend(backend)) throw Error(backend + " backend unavailable");
  await tf.ready();
  const m = await self.cocoSsd.load({ base: "lite_mobilenet_v2" });
  return {
    dtype: "tfjs " + backend,
    step: (c) => m.detect(c, 20, 0.3),
    describe: (out) => ({ found: out.slice(0, 6).map((d) => `${d.class} ${d.score.toFixed(2)}`), vehicles: out.filter((d) => VEHICLES.has(d.class)).length }),
    dispose: () => m.dispose(),
  };
}
async function hf(key) {
  const def = HF[key];
  const T = await import(TRANSFORMERS);
  T.env.allowLocalModels = false;
  const { pipeline, RawImage, AutoProcessor, CLIPVisionModelWithProjection } = T;
  const dtype = device !== "webgpu" ? def.dtype.wasm : f16 ? def.dtype.webgpu : def.noF16;
  if (def.kind === "clip") {
    const processor = await AutoProcessor.from_pretrained(def.repo);
    const m = await CLIPVisionModelWithProjection.from_pretrained(def.repo, { device, dtype });
    const embed = async (c) => { const { image_embeds } = await m(await processor(RawImage.fromCanvas(c))); return image_embeds.normalize().tolist()[0]; };
    return {
      dtype, step: embed,
      after: async () => { synthetic(); return { embedding: await embed(frame) }; },
      describe: (v) => ({ dims: v.length }),
      dispose: () => m.dispose(),
    };
  }
  const task = def.kind === "detect" ? "object-detection" : "depth-estimation";
  const pipe = await pipeline(task, def.repo, { device, dtype });
  let sizeApplied = null;
  if (size) {
    const ip = pipe.processor?.image_processor ?? pipe.processor;
    if (ip && "size" in ip) { ip.size = { height: size, width: size }; sizeApplied = size; } else sizeApplied = "not applied";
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

async function run() {
  const t = {};
  let m = null;
  try {
    status(model === "coco" ? "loading" : "downloading or loading the model");
    const t0 = performance.now();
    m = model === "coco" ? await coco(device) : await hf(model);
    t.dtype = m.dtype;
    if (m.sizeApplied != null) t.sizeApplied = m.sizeApplied;
    t.loadMs = Math.round(performance.now() - t0);
    status("getting a picture");
    let input = await nextFrame();
    status("first run");
    let s = performance.now();
    let out = await m.step(frame);
    t.firstRunMs = Math.round(performance.now() - s);
    const times = [];
    for (let i = 0; i < RUNS; i++) {
      status(`run ${i + 1} of ${RUNS}`);
      input = await nextFrame();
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
    const extra = m.after ? await m.after() : null;
    t.status = "ok";
    send({ type: "result", data: t, extra });
  } catch (e) {
    send({ type: "result", data: { ...t, status: "failed", error: msg(e) } });
  } finally {
    try { await m?.dispose(); } catch {}
  }
}
run();
