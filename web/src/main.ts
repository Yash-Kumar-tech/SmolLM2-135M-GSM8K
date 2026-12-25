import '@fontsource/inter/400.css';
import '@fontsource/inter/500.css';
import '@fontsource/inter/600.css';
import '@fontsource/jetbrains-mono/400.css';
import '@fontsource/jetbrains-mono/500.css';
import { ensureLoaded, isDownloaded, listModels, solve, stop } from './client';
import { format, formatNumber, runProgram } from './python';
import type { ModelInfo } from './shared';
import { finalAnswer, stepLines } from './steps';

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const question = $<HTMLTextAreaElement>('question');
const program = $('program');
const answer = $('answer');
const go = $<HTMLButtonElement>('go');
const menu = $<HTMLSelectElement>('model');

const EXAMPLES: [string, string][] = [
  ['Bakery', 'A baker makes 12 trays of 8 muffins every morning. He sells 70 muffins for $3 each and the rest at half price. How much money does he earn in a day?'],
  ['Road trip', 'Mira drives for 3 hours at 60 km per hour, then for 2 hours at 45 km per hour. Her car uses 1 litre of fuel for every 15 km. How many litres of fuel does she use?'],
  ['Savings', 'Omar saves $15 a week. His sister saves twice as much. After 6 weeks they buy a $180 bicycle together. How much money do they have left?'],
  ['Reading', 'Priya is reading a 240-page book. She reads 18 pages a day for the first 5 days, then 25 pages a day. How many days in total does she need to finish the book?'],
];

let models: ModelInfo[] = [];
let busy = false;
let loading = false; // waiting for the model
let runId = 0; // a run that was stopped while loading must not come back later
let output = ''; // what the model wrote
let edited = false;

// ---------------------------------------------------------------- program view

const rows = () => [...program.querySelectorAll<HTMLElement>('.code')];
const source = () => rows().map((r) => r.textContent ?? '').join('\n');

function addRow(line: string) {
  const row = document.createElement('div');
  row.className = 'row';
  const code = document.createElement('div');
  code.className = 'code';
  code.spellcheck = false;
  const value = document.createElement('div');
  value.className = 'value';
  row.append(code, value);
  program.append(row);
  setLine(code, line);
}

function setLine(code: HTMLElement, line: string) {
  if (code.textContent !== line) code.textContent = line;
  code.classList.toggle('note', line.trimStart().startsWith('#'));
}

/** Run the first `lines` lines and show the value set on each. */
function showValues(lines: number) {
  const run = runProgram(rows().slice(0, lines).map((r) => r.textContent ?? '').join('\n'));
  [...program.children].forEach((row, i) => {
    const v = run.trace.get(i + 1);
    const cell = row.querySelector('.value')!;
    const shown = v === undefined ? '' : format(v);
    if (cell.textContent !== shown) cell.textContent = shown;
    row.classList.toggle('bad', !busy && run.error?.line === i + 1);
  });
  return run;
}

const writesSteps = () => current()?.format === 'steps';

function drawSteps() {
  const lines = stepLines(output);
  while (program.children.length > lines.length) program.lastElementChild!.remove(); // the start of an invented question
  lines.forEach(({ text, value }, i) => {
    if (i < program.children.length) setLine(rows()[i], text);
    else addRow(text);
    program.children[i].querySelector('.value')!.textContent = value;
  });
}

function drawOutput() {
  if (writesSteps()) return drawSteps();
  const lines = output.replace(/^\n/, '').split('\n');
  lines.forEach((line, i) => (i < program.children.length ? setLine(rows()[i], line) : addRow(line)));
  if (busy) showValues(lines.length - 1); // the last line is still being written
}

function showAnswer(problem = '') {
  if (writesSteps()) {
    const value = finalAnswer(output);
    // as in the evaluations, an answer counts even if the model never stopped writing
    return drawAnswer(value, value !== null ? '' : problem || 'The model never gave a final answer.');
  }
  const run = showValues(program.children.length);
  const where = run.error?.line ? `Line ${run.error.line}: ` : '';
  const wrong = run.error ? `${where}${run.error.message}.` : 'The program never sets "result" to a number.';
  drawAnswer(run.value, problem || (run.value === null ? wrong : ''));
}

function drawAnswer(value: number | null, problem: string) {
  answer.hidden = false;
  $('reset').hidden = !edited;
  $('answer-label').textContent = edited ? 'Answer after your changes' : 'Answer';
  const good = value !== null && !problem;
  $('answer-value').textContent = good ? formatNumber(value) : 'No answer';
  $('answer-value').classList.toggle('none', !good);
  $('answer-note').textContent = good ? accuracyNote() : problem;
}

const percent = (share: number) => `${Math.round(share * 100)}%`;
const accuracyNote = () => {
  const a = current()?.accuracy;
  return a === undefined
    ? 'The model can be wrong, so check the steps.'
    : `This model gets about ${percent(a)} of school math word problems right, so check the steps.`;
};

function setEditable(on: boolean) {
  rows().forEach((r, i) => {
    if (on) {
      r.setAttribute('contenteditable', 'plaintext-only');
      r.setAttribute('role', 'textbox');
      r.setAttribute('aria-label', `Program line ${i + 1}`);
    } else r.removeAttribute('contenteditable');
  });
}

program.addEventListener('input', (ev) => {
  const code = ev.target as HTMLElement;
  if (/\n/.test(code.textContent ?? '')) code.textContent = code.textContent!.replace(/\s*\n\s*/g, ' '); // pasted lines
  code.classList.toggle('note', (code.textContent ?? '').trimStart().startsWith('#'));
  edited = source() !== output.replace(/^\n/, '');
  showAnswer();
});
program.addEventListener('keydown', (ev) => {
  if (ev.key === 'Enter') {
    ev.preventDefault();
    (ev.target as HTMLElement).blur();
  }
});
$('reset').addEventListener('click', () => {
  edited = false;
  drawOutput();
  showAnswer();
});

// ---------------------------------------------------------------- solving

const current = () => models.find((m) => m.id === menu.value);

function setBusy(on: boolean) {
  busy = on;
  go.textContent = on ? 'Stop' : 'Solve';
  document.body.classList.toggle('busy', on);
  menu.disabled = on;
}

function progress(msg: string, pct: number | null) {
  $('progress').hidden = pct === null;
  $('progress-bar').style.width = `${pct ?? 0}%`;
  $('status').textContent = msg;
}

async function start() {
  const text = question.value.trim();
  const model = current();
  if (busy || !text || !model) return;
  output = '';
  edited = false;
  program.replaceChildren();
  answer.hidden = true;
  setBusy(true);
  const mine = ++runId;
  let problem = '';
  try {
    loading = true;
    const threads = await ensureLoaded(model, progress);
    if (mine !== runId) return;
    loading = false;
    progress(`${threads} thread${threads > 1 ? 's' : ''}`, null);
    const r = await solve(text, (piece) => {
      output += piece;
      drawOutput();
    });
    if (r.tokens > 1) progress(`${r.tokens} tokens · ${Math.round(r.tokens / (r.ms / 1000))} per second`, null);
    if (r.reason === 'aborted') problem = 'Stopped before the solution was finished.';
    if (r.reason === 'length') problem = 'The model did not finish its solution.';
  } catch (e) {
    if (mine !== runId) return;
    loading = false;
    problem = e instanceof Error ? e.message : String(e);
    progress('', null);
  }
  setBusy(false);
  if (output) drawOutput();
  showAnswer(problem);
  setEditable(!writesSteps());
  answer.scrollIntoView({ block: 'nearest' });
}

go.addEventListener('click', () => {
  if (!busy) void start();
  else if (!loading) stop();
  else {
    runId++; // the download itself goes on, ready for the next try
    loading = false;
    setBusy(false);
  }
});
question.addEventListener('keydown', (ev) => {
  if (ev.key === 'Enter' && !ev.shiftKey && !ev.isComposing) {
    ev.preventDefault();
    void start();
  }
});
const grow = () => {
  question.style.height = 'auto';
  question.style.height = `${question.scrollHeight}px`;
};
question.addEventListener('input', grow);

for (const [name, text] of EXAMPLES) {
  const b = document.createElement('button');
  b.textContent = name;
  b.addEventListener('click', () => {
    if (busy) return;
    question.value = text;
    grow();
    void start();
  });
  $('examples').append(b);
}

// ---------------------------------------------------------------- page chrome

const store = {
  get: (k: string) => {
    try {
      return localStorage.getItem(k);
    } catch {
      return null; // storage can be blocked
    }
  },
  set: (k: string, v: string) => {
    try {
      localStorage.setItem(k, v);
    } catch {}
  },
};

function setTheme(dark: boolean) {
  document.documentElement.classList.toggle('dark', dark);
  $('theme').textContent = dark ? 'light' : 'dark';
}
setTheme((store.get('math-theme') ?? (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light')) === 'dark');
$('theme').addEventListener('click', () => {
  const dark = !document.documentElement.classList.contains('dark');
  setTheme(dark);
  store.set('math-theme', dark ? 'dark' : 'light');
});

const help = $('help');
const toggleHelp = (open: boolean) => {
  help.hidden = !open;
  $('fab').setAttribute('aria-expanded', String(open));
};
$('fab').addEventListener('click', () => toggleHelp(help.hidden));
document.addEventListener('keydown', (ev) => ev.key === 'Escape' && toggleHelp(false));

/** Describe the chosen model, and say whether it still has to be downloaded. */
async function showModel() {
  const m = current()!;
  $('about').textContent = m.about;
  const here = await isDownloaded(m);
  if (current() === m && !busy) progress(here ? 'Downloaded, ready to use' : `${Math.round(m.bytes / 1e6)} MB download on first use`, null);
}
menu.addEventListener('change', () => {
  store.set('math-model', menu.value);
  output = ''; // what is on the page came from another model
  edited = false;
  program.replaceChildren();
  answer.hidden = true;
  void showModel();
});

listModels()
  .then((list) => {
    models = list.models;
    for (const name of new Set(models.map((m) => m.group))) {
      const group = document.createElement('optgroup');
      group.label = name;
      for (const m of models.filter((m) => m.group === name))
        group.append(new Option(m.accuracy === undefined ? m.label : `${percent(m.accuracy)} · ${m.label}`, m.id));
      menu.append(group);
    }
    const saved = store.get('math-model');
    menu.value = models.some((m) => m.id === saved) ? saved! : list.default;
    menu.hidden = models.length < 2;
    void showModel();
    go.disabled = false;
  })
  .catch((e) => progress(e.message, null));
grow();
