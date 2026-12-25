// Types and constants used by both the UI thread and the inference worker.

/** One entry of models.json, written by mathlm/inference/export_onnx.py. */
export interface ModelInfo {
  id: string;
  label: string;
  file: string;
  bytes: number;
  /** changes whenever the file does, so a browser never keeps using an old copy */
  version: string;
  /** share of GSM8K test questions answered correctly, 0..1 */
  accuracy?: number;
  /** heading in the model menu */
  group: string;
  /** what the model writes: a Python program, or prose steps ending in "#### answer" */
  format: 'program' | 'steps';
  /** trained with a calculator that fills in the results */
  calculator?: boolean;
  /** one or two sentences for the page */
  about: string;
}

export const CACHE = 'math-lm-v1';
export const fileUrl = (base: string, m: ModelInfo) => `${base}/${m.file}`;
export const cacheKey = (base: string, m: ModelInfo) => `${fileUrl(base, m)}?v=${m.version}`;

export type StopReason = 'eos' | 'length' | 'aborted';

export type ToWorker =
  | { type: 'init'; base: string; model: ModelInfo }
  | { type: 'solve'; rid: number; question: string }
  | { type: 'abort' };

export type FromWorker =
  | { type: 'status'; msg: string; pct: number }
  | { type: 'ready'; threads: number }
  | { type: 'text'; rid: number; text: string }
  | { type: 'done'; rid: number; reason: StopReason; tokens: number; ms: number }
  | { type: 'error'; rid?: number; message: string };
