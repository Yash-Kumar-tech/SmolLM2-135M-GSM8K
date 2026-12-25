"""How far do the untrained models get by prompting alone? Greedy, fixed prompts (none was tuned), base and Instruct model.

    python -m mathlm.evaluate.prompted --split test --out DIR [--n 0] [--only base:instruction ...]

strict = the number after the last '####' (the rule of all other evaluations); loose = the last number in the answer.
At most 256 new tokens, like the other evaluations (512 did not help on dev). Texts go to DIR/<split>_<model>_<prompt>.jsonl.
"""
import argparse
import json
import os
import re
import time

import torch

from mathlm.common import NUM, extractAnswer, getDataset, getModel, getTokenizer, isCorrect
from mathlm.dataset import SPLIT_FILE, GSM8KDataset
from mathlm.engine import Engine
from mathlm.evaluate.worked import wilson

MODELS = {"base": "HuggingFaceTB/SmolLM2-135M", "instruct": "HuggingFaceTB/SmolLM2-135M-Instruct"}
INSTR = "Solve the math problem step by step. End with the final numeric answer after '####'."        # as in ../baseline
EXPLICIT = ("Solve the math problem below. Write the calculation for each step on its own line. The last line of your answer must "
            "have the form '#### <number>', with the final number and nothing else.")     # a real example number gets copied


def shots():
    ds = getDataset(split = "train")
    rows = [ds[i] for i in json.load(open(SPLIT_FILE))["shots"]]
    return [(r["question"], re.sub(r"<<.*?>>", "", r["answer"])) for r in rows]


def basePrompts(q, ex):
    fewshot = "".join(f"Question: {a}\nAnswer: {b}\n\n" for a, b in ex) + f"Question: {q}\nAnswer:"
    return {"instruction": f"{INSTR}\n\nQuestion: {q}\nAnswer:", "explicit": f"{EXPLICIT}\n\nQuestion: {q}\nAnswer:",
            "4shot": fewshot, "explicit_4shot": f"{EXPLICIT}\n\n{fewshot}"}


def chatPrompts(q, ex, tok):
    chat = lambda *turns: tok.apply_chat_template([{"role": ("user", "assistant")[i % 2], "content": t} for i, t in enumerate(turns)],
                                                  tokenize = False, add_generation_prompt = True)
    return {"question": chat(q), "instruction": chat(f"{INSTR}\n\n{q}"), "explicit": chat(f"{EXPLICIT}\n\n{q}"),
            "explicit_4shot": chat(*(t for a, b in ex for t in (f"{EXPLICIT}\n\n{a}", b)), f"{EXPLICIT}\n\n{q}")}


def loose(text):
    m = re.findall(NUM, text)
    return m[-1].replace(",", "").rstrip(".") if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default = "dev", choices = ["dev", "test"])
    ap.add_argument("--out", required = True)
    ap.add_argument("--n", type = int, default = 0)
    ap.add_argument("--only", nargs = "*", default = [])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok = True)
    ds, ex = GSM8KDataset(split = a.split), shots()
    items = [ds[i] for i in range(a.n or len(ds))]
    qs = [x["prompt"][len("Question: "):-len("\nAnswer:")] for x in items]
    for name, path in MODELS.items():
        tok = getTokenizer(path)
        prompts = [basePrompts(q, ex) if name == "base" else chatPrompts(q, ex, tok) for q in qs]
        kinds = [k for k in prompts[0] if not a.only or f"{name}:{k}" in a.only]
        if not kinds:
            continue
        model = getModel(path).half().eval()                                    # fp16 as in the engine; saves memory on a 4 GB GPU
        for k in kinds:
            t = time.time()
            texts = [p[k] for p in prompts]
            size = (max(map(len, tok(texts, add_special_tokens = False).input_ids)) + 256 + 127) // 128 * 128
            engine = Engine(model, tok, slots = 128 if size <= 640 else 24, maxLen = size)
            _, comps = engine.generate(texts, temperature = 0, maxNew = 256)
            rows = []
            for i, (c, x) in enumerate(zip(comps, items)):
                text = tok.decode(c[0], skip_special_tokens = True).split("Question:")[0]
                pred = extractAnswer(text)
                rows.append({"i": i, "gold": x["gold"], "pred": pred, "correct": bool(isCorrect(pred, x["gold"])),
                             "format": pred is not None, "looseCorrect": bool(isCorrect(loose(text), x["gold"])), "text": text})
            with open(f"{a.out}/{a.split}_{name}_{k}.jsonl", "w", encoding = "utf-8") as fh:
                fh.writelines(json.dumps(r) + "\n" for r in rows)
            n, total = len(rows), lambda key: sum(r[key] for r in rows)
            lo, hi = wilson(total("correct"), n)
            print(f"{a.split} {name:8} {k:14} strict {total('correct') / n:6.2%} [{lo:.1%}, {hi:.1%}] | loose {total('looseCorrect') / n:6.2%} | "
                  f"writes #### {total('format') / n:.1%} | {time.time() - t:.0f}s, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush = True)
            del engine
            torch.cuda.empty_cache()
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
