# math-lm web

A 135M-parameter language model that solves math word problems, running entirely in your browser. You type a problem, the
model writes a small Python program, and a built-in interpreter runs it line by line. Every line can be edited, and the
answer updates as you type.

The model is [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M), fine-tuned on synthetic problems
([TinyGSM](https://huggingface.co/datasets/TinyGSM/TinyGSM)) and then trained with reinforcement learning (GRPO). It answers
69.7% of the GSM8K, 82.0% of the SVAMP and 80.1% of the ASDiv test questions correctly, measured before the weights were compressed to int8 for the browser.

The model menu also offers the versions made along the way, from the original model to the best one, so you can see what each
training step changed. The early ones write their solution as text instead of a program.

## Run it
Everything below runs from this `web/` folder.
```bash
npm install
npm run dev        # uses the files in ./models
npm test           # the interpreter, checked against its Python original
npm run build      # type check + production build in dist/
```
On Windows, run these from `C:\...` with a capital drive letter; Vite fails with a lowercase one.

## Models
The app reads `models.json` from a model folder and offers what it lists, so a new model needs no change in the app. The models are not in git. Make them
from the published model with the exporter, **from the repository root** (it needs `pip install onnx`, and only converts what is new):
```bash
python -m mathlm.inference.export_onnx mathlm/inference/web_models.json web/models
```
To add one, give it an entry in [`web_models.json`](../mathlm/inference/web_models.json) (`model` or `run`, label, accuracy, format); `--repo` points `run` at your own checkpoints.

- **Locally**, the folder is `web/models` (not in git, not copied into builds).
- **In production**, the app downloads from the `onnx/` folder of
  [the model repository](https://huggingface.co/Yash03813/SmolLM2-135M-GSM8K). To use your own, upload the folder as it is to a Hugging Face
  repo and set `VITE_MODEL_BASE=https://huggingface.co/<user>/<repo>/resolve/main` when building, or the repository variable `MODEL_BASE`
  for the deploy workflow.

The browser keeps the model in its Cache API. `version` in `models.json` changes with the file, so an update is always picked up.

## Code
| File | What it does |
|---|---|
| `index.html` | markup and styles |
| `src/main.ts` | the page: question, program rows, answer |
| `src/client.ts` | talks to the worker |
| `src/worker.ts`, `src/engine.ts` | model download, ONNX Runtime (WASM), greedy decoding |
| `src/text.ts` | tokenizer and prompt format |
| `src/steps.ts` | the older models' format: calculator, final answer |
| `src/python.ts` | safe interpreter for the Python subset the model writes; port of [`pycode.py`](../mathlm/pycode.py), never uses `eval` |

Multi-threaded WASM needs cross-origin isolation. The dev and preview servers send the headers; on GitHub Pages
`public/coi-serviceworker.js` adds them, reloading the page once on the first visit.

## License
Code: [MIT-0](LICENSE).
