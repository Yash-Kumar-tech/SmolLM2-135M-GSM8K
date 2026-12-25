import json
import os
import time
import itertools
import random
from tqdm import tqdm
from mathlm.common import sampleCompletions, reward, getModel, getTokenizer, loadJsonl, saveJsonl
from mathlm.dataset import GSM8KDataset
import argparse
import torch

def buildPairs(
    model,
    tokenizer,
    dataset,
    k: int = 8,
    pairsPerQuestion: int = 2,
    batchSize: int = 16,
    startIdx: int = 0,
    stats: dict | None = None,
    quiet: bool = False,
) -> list[dict]:
    allPairs, hasCorrect, hasMixed, nQuestions = [], 0, 0, len(dataset)

    for start in tqdm(range(0, nQuestions, batchSize), disable = quiet):
        batch = [dataset[i] for i in range(start, min(start + batchSize, nQuestions))]
        prompts = [b["prompt"] for b in batch]
        golds = [b["gold"] for b in batch]

        out = sampleCompletions(model, tokenizer, prompts, n = k)
        texts, finished = out["texts"], out["finished"]

        for i, (prompt, gold) in enumerate(zip(prompts, golds)):
            correct, incorrect = [], []
            for j in range(i * k, (i + 1) * k):
                text = texts[j]
                comp = text + (tokenizer.eos_token if finished[j] else "")
                if reward(text, gold) == 1.0:
                    correct.append(comp)
                else:
                    incorrect.append(comp)

            if correct:
                hasCorrect += 1
            if correct and incorrect:
                hasMixed += 1
                candidates = list(itertools.product(correct, incorrect))
                random.shuffle(candidates)
                for chosen, rejected in candidates[:pairsPerQuestion]:
                    allPairs.append({
                        "prompt": prompt,
                        "chosen": chosen,
                        "rejected": rejected,
                        "gold": gold,
                        "qIdx": startIdx + start + i,
                    })
    if stats is not None:
        stats["questions"] = nQuestions
        stats["hasCorrect"] = hasCorrect
        stats["hasMixed"] = hasMixed
    if quiet:
        return allPairs
    print(f"Questions: {nQuestions}")
    print(f">=1 Correct: {hasCorrect / nQuestions:.3f} ({hasCorrect}/{nQuestions})")
    print(f"Mixed outcomes: {hasMixed / nQuestions:.3f} ({hasMixed}/{nQuestions})")
    print(f"Total pairs: {len(allPairs)}")

    if allPairs:
        meanChosen = sum(len(p["chosen"]) for p in allPairs) / len(allPairs)
        meanRejected = sum(len(p["rejected"]) for p in allPairs) / len(allPairs)
        print(f"Mean Length (chars) - chosen: {meanChosen:.1f}, rejected: {meanRejected:.1f}")

    return allPairs

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required = True)
    p.add_argument("--out", default = "pairs.jsonl")
    p.add_argument("--k", type = int, default = 8)
    p.add_argument("--maxQuestions", type = int, default = 0)   # 0 = all
    p.add_argument("--batchSize", type = int, default = 16,
                   help = "questions per generate call (x k sequences); lower it on small GPUs")
    p.add_argument("--fp32", action = "store_true", help = "sample in fp32 instead of bf16 (about 4x slower here)")
    p.add_argument("--shard", type = int, default = 120, help = "questions per checkpointed shard")
    a = p.parse_args()
    random.seed(0)
    tok, model = getTokenizer(a.ckpt), getModel(a.ckpt, device = "cuda" if torch.cuda.is_available() else "cpu")
    if not a.fp32:
        # Pairs are just data: sampling in bf16 halves weight/KV traffic. DPO recomputes every logp in fp32.
        model = model.to(torch.bfloat16)
    ds = GSM8KDataset("train")
    total = a.maxQuestions or len(ds)

    # Resumable: pairs are appended per shard and progress (+ running stats) is kept in <out>.progress.json
    progPath = a.out + ".progress.json"
    prog = {"done": 0, "questions": 0, "hasCorrect": 0, "hasMixed": 0, "pairs": 0}
    if os.path.exists(progPath) and os.path.exists(a.out):
        prog = json.load(open(progPath))
        print(f"Resuming from question {prog['done']}")
    else:
        open(a.out, "w").close()

    t0 = time.time()
    done0 = prog["done"]
    for s in range(prog["done"], total, a.shard):
        e = min(s + a.shard, total)
        st = {}
        pairs = buildPairs(model, tok, torch.utils.data.Subset(ds, range(s, e)), k = a.k,
                           batchSize = a.batchSize, startIdx = s, stats = st, quiet = True)
        with open(a.out, "a", encoding = "utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in pairs)
        prog["done"] = e
        prog["questions"] += st["questions"]; prog["hasCorrect"] += st["hasCorrect"]
        prog["hasMixed"] += st["hasMixed"]; prog["pairs"] += len(pairs)
        json.dump(prog, open(progPath, "w"))
        rate = (e - done0) / (time.time() - t0)
        print(f"[{e}/{total}] >=1 correct: {prog['hasCorrect'] / prog['questions']:.3f}, "
              f"mixed: {prog['hasMixed'] / prog['questions']:.3f}, pairs: {prog['pairs']}, "
              f"{rate:.2f} q/s, ETA {(total - e) / rate / 60:.0f} min", flush = True)

if __name__ == "__main__":
    main()
