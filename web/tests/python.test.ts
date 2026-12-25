import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { format, formatNumber, runProgram } from '../src/python.ts';

// expected values come from pycode.py, the Python original
const cases: { text: string; value: number | null }[] = JSON.parse(readFileSync(new URL('./python-cases.json', import.meta.url), 'utf8'));

test('same results as the Python interpreter', () => {
  for (const { text, value } of cases) {
    const got = runProgram(text.trim()).value;
    if (value === null || got === null) assert.equal(got, value, text);
    else assert.ok(Math.abs(got - value) <= 1e-12 * Math.abs(value), `${text}: ${got} instead of ${value}`);
  }
});

test('reports the value set on each line', () => {
  const r = runProgram('a = 3\n# note\nb = a * 2.5\ntotal = 0\nfor i in range(3):\n    total += i\nresult = b');
  assert.deepEqual([...r.trace].map(([line, v]) => [line, format(v)]), [[1, '3'], [3, '7.5'], [4, '0'], [6, '3'], [7, '7.5']]);
});

test('keeps earlier values and names the line when a program breaks', () => {
  const r = runProgram('a = 3\nb = a / 0\nresult = b');
  assert.equal(r.value, null);
  assert.equal(r.trace.size, 1);
  assert.deepEqual(r.error, { line: 2, message: 'division by zero' });
  assert.equal(runProgram('a = 1\nb = = 2').error?.line, 2);
});

test('formats numbers for reading', () => {
  assert.equal(formatNumber(1234567.5), '1,234,567.5');
  assert.equal(formatNumber(1 / 3), '0.3333');
  assert.equal(formatNumber(-0), '0');
});
