// Model download, ONNX Runtime session and greedy decoding. Runs inside the worker.
import * as ort from 'onnxruntime-web/wasm';
import { CACHE, cacheKey, fileUrl, type ModelInfo, type StopReason } from './shared';
import { CALC_WINDOW, calculatorReply, ownPart } from './steps';
import { loadText, type Text } from './text';

const NUM_LAYERS = 30;
const KV_SHAPE = [1, 3, 0, 64]; // batch, key/value heads, cached tokens, head size
const MAX_PROMPT = 600; // the exported model has room for 1024 positions
const MAX_NEW = 256; // same limit as in the evaluations
const CACHE_NAMES = Array.from({ length: NUM_LAYERS }, (_, i) => [`key_${i}`, `value_${i}`]).flat();

let text: Text | null = null;
let session: ort.InferenceSession | null = null;
let info: ModelInfo;

/** Download with progress. The Cache API keeps the file, so later visits start at once (it is absent on insecure origins). */
async function download(base: string, model: ModelInfo, onProgress: (share: number) => void): Promise<Uint8Array> {
  const url = fileUrl(base, model);
  const key = cacheKey(base, model);
  const cache = 'caches' in self ? await caches.open(CACHE).catch(() => null) : null;
  const hit = await cache?.match(key);
  if (hit) {
    const buf = new Uint8Array(await hit.arrayBuffer());
    if (buf.length === model.bytes) return buf;
  }
  const res = await fetch(url);
  if (!res.ok || !res.body) throw new Error(`Could not download the model (HTTP ${res.status})`);
  const buf = new Uint8Array(model.bytes);
  let n = 0;
  const reader = res.body.getReader();
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    if (n + value.length > buf.length) throw new Error('The model file does not match models.json');
    buf.set(value, n);
    n += value.length;
    onProgress(n / buf.length);
  }
  if (n !== buf.length) throw new Error('The model download was cut short. Please try again.');
  if (cache) {
    for (const old of await cache.keys()) if (old.url.startsWith(`${url}?`)) await cache.delete(old);
    await cache.put(key, new Response(buf)).catch(() => {}); // a full disk quota must not break the app
  }
  return buf;
}

export async function load(base: string, model: ModelInfo, onStatus: (msg: string, pct: number) => void): Promise<number> {
  const threads = self.crossOriginIsolated ? Math.max(1, Math.min(4, Math.floor((navigator.hardwareConcurrency || 2) / 2))) : 1;
  onStatus('Loading…', 2);
  const mb = (n: number) => Math.round(n / 1e6);
  const [t, buf] = await Promise.all([
    loadText(base),
    download(base, model, (p) => onStatus(`Downloading model: ${mb(p * model.bytes)} / ${mb(model.bytes)} MB`, 2 + p * 93)),
  ]);
  onStatus('Starting…', 97);
  ort.env.wasm.numThreads = threads;
  // Point ORT at emitted copies of its loader and wasm. Without this its thread workers load *this* worker's bundle
  // instead, and creating the session hangs in production builds.
  ort.env.wasm.wasmPaths = {
    mjs: new URL('../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.mjs', import.meta.url).href,
    wasm: new URL('../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm', import.meta.url).href,
  };
  session = await ort.InferenceSession.create(buf, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
  text = t;
  info = model;
  return threads;
}

/** Greedy decoding: the model picks its most likely token at every step, exactly as when it was evaluated. */
export async function solve(
  question: string,
  onText: (piece: string) => void,
  signal: AbortSignal
): Promise<{ reason: StopReason; tokens: number }> {
  if (!session || !text) throw new Error('The model is not loaded');
  let feed = text.prompt(question);
  if (feed.length > MAX_PROMPT) throw new Error('This question is too long for the model. Please shorten it.');
  let past: Record<string, ort.Tensor> = {};
  for (const name of CACHE_NAMES) past[`past_${name}`] = new ort.Tensor('float32', new Float32Array(0), KV_SHAPE);
  const pend: number[] = [];
  const ids: number[] = [];
  let written = '';
  let total = 0;
  while (ids.length < MAX_NEW) {
    total += feed.length;
    const out = await session.run({
      input_ids: new ort.Tensor('int64', BigInt64Array.from(feed, BigInt), [1, feed.length]),
      total: new ort.Tensor('int32', Int32Array.of(total), []),
      ...past,
    });
    const id = Number((out.next.data as BigInt64Array)[0]);
    if (id === text.eos) return { reason: 'eos', tokens: ids.length + 1 };
    past = Object.fromEntries(CACHE_NAMES.map((name) => [`past_${name}`, out[`present_${name}`]]));
    feed = [id];
    ids.push(id);
    if (info.calculator) {
      const reply = calculatorReply(text.decode(ids.slice(-CALC_WINDOW)));
      if (reply) {
        const added = text.encode(reply);
        feed.push(...added);
        ids.push(...added);
      }
    }
    await new Promise((r) => setTimeout(r, 0)); // let an 'abort' message in
    if (signal.aborted) return { reason: 'aborted', tokens: ids.length };
    const piece = feed.map((x) => text!.streamPiece(pend, x)).join('');
    written += piece;
    if (piece) onText(piece);
    if (info.format === 'steps' && ownPart(written) !== written) return { reason: 'eos', tokens: ids.length };
  }
  return { reason: 'length', tokens: ids.length };
}
