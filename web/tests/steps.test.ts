import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { calculate, calculatorReply, finalAnswer, stepLines } from '../src/steps.ts';

// expected values come from arith.py and common.py, the Python originals
const cases: { calc: [string, string | null][]; answers: [string, string | null][] } = JSON.parse(
  readFileSync(new URL('./steps-cases.json', import.meta.url), 'utf8')
);

test('the calculator gives the same text as in training', () => {
  for (const [expr, want] of cases.calc) assert.equal(calculate(expr), want, expr);
  assert.equal(calculatorReply('He has 48/2 = <<48/2='), '24>>');
  assert.equal(calculatorReply('He has 48/2 ='), null);
});

test('the final answer is read as in the evaluations', () => {
  for (const [text, want] of cases.answers) assert.equal(finalAnswer(text), want === null ? null : Number(want), text);
  assert.equal(finalAnswer('#### 5\nQuestion: next one\nAnswer: #### 6'), 5);
});

test('calculator notes move from the text to the value', () => {
  assert.deepEqual(stepLines('\nHe sold 48/2 = <<48/2=24>>24 clips.\nThen <<24*2='), [
    { text: 'He sold 48/2 = 24 clips.', value: '24' },
    { text: 'Then ', value: '' },
  ]);
});
