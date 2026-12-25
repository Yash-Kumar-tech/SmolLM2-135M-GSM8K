// Page-side proxy for the inference worker.
import { CACHE, cacheKey, type FromWorker, type ModelInfo, type StopReason, type ToWorker } from './shared';

/** Folder with models.json, the ONNX files and the tokenizer: ./models while developing, a Hugging Face repo in production
 *  (VITE_MODEL_BASE=https://huggingface.co/<user>/<repo>/resolve/main). */
const MODEL_BASE = (import.meta.env.VITE_MODEL_BASE || new URL('models', document.baseURI).href).replace(/\/$/, '');

export interface SolveResult {
  reason: StopReason;
  tokens: number;
  ms: number;
}
interface Job {
  onText: (piece: string) => void;
  ok: (r: SolveResult) => void;
  err: (e: Error) => void;
}

let worker: Worker | null = null;
let loaded: { id: string; done: Promise<number> } | null = null;
let rid = 0;
const jobs = new Map<number, Job>();

const send = (m: ToWorker) => worker!.postMessage(m);

export async function listModels(): Promise<{ default: string; models: ModelInfo[] }> {
  const res = await fetch(`${MODEL_BASE}/models.json`, { cache: 'no-cache' }).catch(() => null);
  if (!res?.ok) throw new Error(`No models found at ${MODEL_BASE}`);
  return res.json();
}

/** Whether the browser already keeps this version of the model. */
export async function isDownloaded(model: ModelInfo): Promise<boolean> {
  const hit = 'caches' in self && (await caches.match(cacheKey(MODEL_BASE, model), { cacheName: CACHE }).catch(() => undefined));
  return !!hit;
}

/** Load `model`, or switch to it. Switching starts a new worker, which frees the old model's memory. Resolves to the thread count. */
export function ensureLoaded(model: ModelInfo, onStatus: (msg: string, pct: number) => void): Promise<number> {
  if (loaded?.id === model.id) return loaded.done;
  worker?.terminate();
  for (const j of jobs.values()) j.err(new Error('The model was changed'));
  jobs.clear();
  const w = (worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' }));
  const done = new Promise<number>((ok, err) => {
    const fail = (e: Error) => {
      if (worker === w) loaded = null; // the next attempt starts afresh
      err(e);
      for (const j of jobs.values()) j.err(e);
      jobs.clear();
    };
    w.onerror = (ev) => fail(new Error(ev.message || 'The model crashed'));
    w.onmessage = (ev: MessageEvent<FromWorker>) => {
      const m = ev.data;
      if (m.type === 'status') onStatus(m.msg, m.pct);
      else if (m.type === 'ready') ok(m.threads);
      else if (m.type === 'text') jobs.get(m.rid)?.onText(m.text);
      else if (m.type === 'done') {
        jobs.get(m.rid)?.ok(m);
        jobs.delete(m.rid);
      } else if (m.rid === undefined) fail(new Error(m.message));
      else {
        jobs.get(m.rid)?.err(new Error(m.message));
        jobs.delete(m.rid);
      }
    };
  });
  loaded = { id: model.id, done };
  send({ type: 'init', base: MODEL_BASE, model });
  return done;
}

export function solve(question: string, onText: (piece: string) => void): Promise<SolveResult> {
  const id = ++rid;
  return new Promise((ok, err) => {
    jobs.set(id, { onText, ok, err });
    send({ type: 'solve', rid: id, question });
  });
}

export const stop = () => worker && send({ type: 'abort' });
