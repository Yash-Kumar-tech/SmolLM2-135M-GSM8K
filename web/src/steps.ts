// Written solutions, the format of the older models: prose steps, then "#### answer". Some models also had a calculator: they
// write "<<48/2=", the calculator adds "24>>", and they go on. Port of tools.py, arith.py and extractAnswer in common.py.
import { runProgram } from './python.ts';

/** The calculator reads at most this many of the last tokens, as in training. */
export const CALC_WINDOW = 16;

/** The calculator's reply if `tail` ends in a complete request, else null. */
export function calculatorReply(tail: string): string | null {
  const m = /<<([^<>=\n]{1,80})=\n?$/.exec(tail);
  const v = m && calculate(m[1]);
  return v ? `${v}>>` : null;
}

export function calculate(expr: string): string | null {
  const e = expr
    .replace(/[,$%]/g, '')
    .replace(/(?<=[\d\s)])[x×](?=[\d\s(])/g, '*')
    .replace(/÷/g, '/');
  if (!e.trim() || !/^[\d\s.+\-*/()]+$/.test(e) || e.includes('**')) return null;
  const v = runProgram(`result = ${e.trim()}`).value;
  if (v === null || Math.abs(v) >= 1e15) return null;
  if (Math.abs(v - Math.round(v)) < 1e-9) return String(Math.round(v) || 0);
  // Python rounds exact ties to the even digit, toFixed rounds them up. With 4 decimals only odd multiples of 1/32 are ties.
  const low = Math.floor(v * 10000);
  const tie = Math.abs((v * 32) % 2) === 1;
  return (tie ? (low + Math.abs(low % 2)) / 10000 : v).toFixed(4).replace(/0+$/, '').replace(/\.$/, '');
}

/** Models that do not stop by themselves go on to invent the next question; that part never counts. */
export const ownPart = (text: string) => text.split('Question:')[0];

/** The number after the last "####", or null. */
export function finalAnswer(text: string): number | null {
  const all = [...ownPart(text).matchAll(/####\s*\$?\s*(-?\d[\d,]*\.?\d*)/g)];
  return all.length ? Number(all[all.length - 1][1].replace(/,/g, '')) : null;
}

/** Lines for display: calculator notes are taken out of the text and their results listed as the line's value. */
export function stepLines(text: string): { text: string; value: string }[] {
  return ownPart(text)
    .trim()
    .split('\n')
    .map((line) => ({
      text: line.replace(/<<[^<>]*>>/g, '').replace(/<<?[^<>]*>?$/, ''), // the second one is a note still being written
      value: [...line.matchAll(/<<[^<>=]*=([^<>]*)>>/g)].map((m) => m[1]).join(', '),
    }));
}
