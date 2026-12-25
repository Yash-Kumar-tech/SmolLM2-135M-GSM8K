// Inference worker: owns the model, so the page never blocks.
import { load, solve } from './engine';
import type { FromWorker, ToWorker } from './shared';

const post = (m: FromWorker) => (self as unknown as Worker).postMessage(m);
const message = (e: unknown) => (e instanceof Error ? e.message : String(e));
let ctl: AbortController | null = null;
let running: Promise<unknown> = Promise.resolve(); // one session cannot run twice at once: wait for a stopped run's last step

self.onmessage = async (ev: MessageEvent<ToWorker>) => {
  const m = ev.data;
  if (m.type === 'abort') ctl?.abort();
  else if (m.type === 'init') {
    try {
      post({ type: 'ready', threads: await load(m.base, m.model, (msg, pct) => post({ type: 'status', msg, pct })) });
    } catch (e) {
      post({ type: 'error', message: message(e) });
    }
  } else {
    const { rid, question } = m;
    ctl?.abort();
    const mine = (ctl = new AbortController());
    const previous = running;
    const run = (async () => {
      await previous;
      const t = performance.now();
      try {
        const r = await solve(question, (text) => post({ type: 'text', rid, text }), mine.signal);
        post({ type: 'done', rid, ...r, ms: performance.now() - t });
      } catch (e) {
        post({ type: 'error', rid, message: message(e) });
      }
    })();
    running = run;
  }
};
