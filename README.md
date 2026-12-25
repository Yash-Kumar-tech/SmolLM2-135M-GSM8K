# RL on a 135M model: pushing SmolLM2-135M to do math

[Blog post](https://yash-kumar-tech.github.io/blog/2026-12-smol-lm-gsm8k/) · [Models](https://huggingface.co/Yash03813/SmolLM2-135M-GSM8K) · [Web demo](web/)

Can we use the usual post-training stack (SFT → DPO → GRPO, tool use) on a 135M model to teach it school-grade math? This is the code we used to find out:
inference, supervised fine-tuning, reinforcement learning, evaluation, and an app that runs the models in your browser.

The released model, **`9.7M + GRPO (3e-5)`**, answers by writing a short Python program:

| Test set | GSM8K | SVAMP | ASDiv |
|---|---|---|---|
| Accuracy (greedy) | **`69.90%`** | **`77.00%`** | **`78.74%`** |

It is the run with our highest GSM8K test score. A later run that added synthetic questions to GRPO scores `69.67%` there and does better on SVAMP
(`82.00%`) and ASDiv (`80.13%`); you can train it with the commands below.

## Setup

```bash
pip install -e .            # or: pip install -r requirements.txt, and run everything from this folder
python tests/run.py
```

The tests download SmolLM2-135M and GSM8K on first use. Most run on a CPU; some are much faster with a GPU.

## Solve a problem

```bash
python -m mathlm.inference.solve "A baker makes 4 trays of 12 buns and sells 30 of them. How many are left?"
python -m mathlm.inference.solve "..." --model path/to/checkpoint --format steps           # your own checkpoint
python -m mathlm.inference.solve                                                          # type questions one by one
```

## Repository

| Path | What is in it |
|---|---|
| `mathlm/inference/` | `solve.py`, and `export_onnx.py` for the web demo |
| `mathlm/sft/` | `worked.py` (rounds 1–4), `programs.py` (rounds 5–6) |
| `mathlm/rl/` | `pairs.py` and `dpo.py`, `grpo.py` (rounds 1–4), `fast_grpo.py` (rounds 5–6) |
| `mathlm/data/` | TinyGSM preparation, arithmetic drills, self-generated solutions, GRPO question pools, teacher-written questions |
| `mathlm/evaluate/` | GSM8K test, majority voting, prompting-only baselines, ARC and HellaSwag |
| `mathlm/*.py` | shared pieces: the sampler (`engine.py`), calculator, safe interpreter (`pycode.py`), dataset split |
| `web/` | the browser demo ([its README](web/README.md)) |

**Strict split:** `mathlm/split.json` fixes `1,000` dev questions, `4` few-shot examples and a `6,469`-question train pool, all from GSM8K **train**. Keep the
test split for finished models.

Each training run fits on a single RTX 2080 Ti (11 GB). Preparing the `9.74M`-program set takes a few hours and tens of GB of disk. Every script lists its
options with `--help`.

## Rounds 1–4: worked solutions ending in `#### answer`

The commands in this and the next section carry the settings of our runs where they differ from the scripts' defaults.

Can a standard SFT → DPO → GRPO stack get a 135M model off the ground?

```bash
python -m mathlm.sft.worked --out runs/sft                              # Plain SFT on GSM8K
python -m mathlm.rl.pairs --ckpt CKPT --out runs/pairs.jsonl            # preference pairs, then DPO
python -m mathlm.rl.dpo --ckpt CKPT --pairs runs/pairs.jsonl --out runs/dpo --lr 1e-6
python -m mathlm.rl.grpo --ckpt CKPT --out runs/grpo --steps 300 --batchSize 32 --microBatchSize 4 --lr 3e-6      # GRPO

# calculator, rewards and curricula
python -m mathlm.sft.worked --tools --out runs/tool_sft                 # Tool SFT
python -m mathlm.rl.grpo --tool --ckpt CKPT --out runs/tool_grpo --steps 300 --batchSize 32 --microBatchSize 4 --lr 3e-6
python -m mathlm.rl.grpo --tool --ckpt CKPT --out runs/cur_grpo --steps 300 --batchSize 16 --groupSize 16 --lr 3e-6 --promptPool runs/pool.jsonl   # Curriculum GRPO
                                                                        # reward variants: --processWeight, --milestoneWeight, --gatedReward
python -m mathlm.data.drills --out runs/arith.jsonl                     # arithmetic drills, for sft.worked --jsonl
python -m mathlm.data.sample_solutions --tool --ckpt CKPT --out runs/shard.jsonl       # sample solutions from a model ...
python -m mathlm.data.build_sft runs/shard.jsonl --sftOut runs/rft.jsonl --poolOut runs/pool.jsonl   # ... for Self-Gen SFT and curriculum GRPO
```

## Rounds 5–6: Python programs

What if the real limit is data? These rounds train on [TinyGSM](https://huggingface.co/datasets/TinyGSM/TinyGSM) programs.

```bash
python -m mathlm.data.tinygsm --out DATA                                # download, filter against GSM8K dev/test, tokenize
python -m mathlm.sft.programs --data DATA --out runs/sft_full --examples 0 --lr 3e-4 --compile            # TinyGSM SFT (9.7M)
python -m mathlm.rl.fast_grpo --ckpt runs/sft_full/best --out runs/grpo --prompts 64 --lr 3e-5 --steps 1000 --compile

# more GRPO questions, keeping those the model solves only sometimes (Mixed GRPO)
python -m mathlm.data.rl_pool draw  --data DATA --out runs/questions.jsonl --n 120000
python -m mathlm.data.rl_pool score --questions runs/questions.jsonl --ckpt runs/sft_full/best --out runs/scored.jsonl
python -m mathlm.rl.fast_grpo --ckpt runs/sft_full/best --out runs/mixed --pool "runs/scored*.jsonl" --gsmShare 0.25 --prompts 64 --lr 3e-5 --steps 1500 --compile
```

`mathlm.sft.programs` also runs on several GPUs with `torchrun -m mathlm.sft.programs ...`. `mathlm.data.teacher` writes new GRPO questions with a larger
teacher model behind a llama.cpp server.

## Our samplers

- **`engine.py`:** batched sampling with a KV cache and recorded CUDA graphs for SmolLM2/Llama models. On a 2080 Ti it went from `849` tok/s (`generate`) to
  `2,332` tok/s at the same batch size, and `~11,500` tok/s at twice the batch, with identical greedy output on `300/300` questions.
- **`calculator.py`:** the model writes `<<48/2=` and the decoding loop injects `24>>`. There is one version for `engine.py`, one for `generate`
  (`CalculatorProcessor`) and a standalone loop.
- **`pycode.py`:** runs the programs with a small interpreter (no `exec`, imports or files).

## Evaluation

```bash
python -m mathlm.evaluate.programs NAME=CKPT --split test --out runs/eval          # program models, greedy and optional voting
python -m mathlm.evaluate.worked NAME=CKPT --out runs/eval                         # worked-solution models (tool:CKPT for the calculator)
python -m mathlm.evaluate.vote NAME:FORMAT:CKPT --out runs/votes                   # majority voting; format program|steps|calc|shots
python -m mathlm.evaluate.prompted --split test --out runs/prompted                # base and Instruct models by prompting alone
python -m mathlm.evaluate.multiple_choice --out runs/mc --ckpts NAME=CKPT          # ARC and HellaSwag (parquet files in data_ext/mc/)
```

SVAMP and ASDiv (`mathlm/mathsets.py`) are final test sets only. Download `SVAMP.json` and `ASDiv.xml` from their repositories into `data_ext/`.

## License

MIT for the code (the web demo keeps its own [MIT-0 license](web/LICENSE)). The model weights on Hugging Face are Apache 2.0, like SmolLM2, which they are built from.
