"""TinyGSM -> filtered, decontaminated, pre-tokenised training data.

    python -m mathlm.data.tinygsm --out DIR [--shards 17] [--workers 16]

Per shard: download, keep a row if its program runs in our interpreter and gives a finite non-negative number, and its
question shares no word 8-gram (numbers and punctuation removed) with any dev or test question. Writes
DIR/tok_XX.bin (uint16 tokens) and DIR/idx_XX.npy (columns: start, promptLen, totalLen, questionHash).
TinyGSM was generated from GSM8K *train* questions, which include our dev set, so dev can still read a little high.
"""
import argparse
import hashlib
import json
import os
import re
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np

from mathlm.pycode import flattenProgram, runCode

MAX_TOKENS = 512


def words(q):
    return re.findall(r"[a-z]+", q.lower())


def grams(q, k = 8):
    w = words(q)
    return {" ".join(w[i: i + k]) for i in range(len(w) - k + 1)}


def prompt(q):
    return f"Question: {q}\nAnswer:"


def blockedGrams():
    from mathlm.common import getDataset
    from mathlm.dataset import GSM8KDataset
    train = getDataset("openai/gsm8k", "train")
    qs = [train[i]["question"] for i in GSM8KDataset(split = "dev").indices]
    qs += list(getDataset("openai/gsm8k", "test")["question"])
    return set().union(*map(grams, qs)), {" ".join(words(q)) for q in qs}


def usable(q, code, blocked, exact, why):
    q = " ".join(q.split())
    if len(q) < 30 or not re.search(r"\d", q):
        why["too short or no numbers"] += 1
        return None
    program = flattenProgram(code)
    v = runCode(program) if program else None
    if v is None:
        why["program not runnable"] += 1
        return None
    if v < 0:
        why["negative result"] += 1
        return None
    if " ".join(words(q)) in exact or not blocked.isdisjoint(grams(q)):
        why["overlaps dev or test"] += 1
        return None
    return q, program


def setBlocked(value):
    global _blocked
    _blocked = value


def doPart(job):
    """One slice of one shard."""
    path, part, parts, out, tokName = job
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokName)
    pf = pq.ParquetFile(path)
    why, toks, idx, pos = Counter(), [], [], 0
    rng = np.random.default_rng(0)
    for g in range(part, pf.num_row_groups, parts):
        for batch in pf.iter_batches(batch_size = 4000, row_groups = [g], columns = ["question", "code"]):
            cols = batch.to_pydict()
            rows = []
            for q, code in zip(cols["question"], cols["code"]):
                why["rows"] += 1
                r = usable(q, code, *_blocked, why)
                if r:
                    rows.append(r)
            if not rows:
                continue
            P = tok([prompt(q) for q, _ in rows], add_special_tokens = False).input_ids
            C = tok(["\n" + c + tok.eos_token for _, c in rows], add_special_tokens = False).input_ids
            for (q, _), p, c in zip(rows, P, C):
                if len(p) + len(c) > MAX_TOKENS:
                    why["too long"] += 1
                    continue
                h = int.from_bytes(hashlib.blake2b(" ".join(q.lower().split()).encode(), digest_size = 8).digest(),
                                   "little", signed = True)
                idx.append((pos, len(p), len(p) + len(c), h))
                toks.append(np.array(p + c, dtype = np.uint16))
                pos += len(p) + len(c)
                why["kept"] += 1
    name = os.path.basename(path).split("-")[1][-2:] + f"{part:02d}"
    np.concatenate(toks or [np.zeros(0, np.uint16)]).tofile(f"{out}/tok_{name}.bin")
    np.save(f"{out}/idx_{name}.npy", np.array(idx, dtype = np.int64).reshape(-1, 4))
    return why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required = True)
    ap.add_argument("--raw", default = "", help = "where the parquet files are kept (default OUT/raw)")
    ap.add_argument("--shards", type = int, nargs = "*", default = list(range(17)))
    ap.add_argument("--workers", type = int, default = 16)
    ap.add_argument("--parts", type = int, default = 4, help = "slices per shard (by row group)")
    ap.add_argument("--tokenizer", default = "HuggingFaceTB/SmolLM2-135M")
    a = ap.parse_args()
    raw = a.raw or f"{a.out}/raw"
    os.makedirs(a.out, exist_ok = True)
    os.makedirs(raw, exist_ok = True)
    paths = [f"{raw}/data/train-{s:05d}-of-00017.parquet" for s in a.shards]
    t = time.time()
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        from huggingface_hub import snapshot_download
        snapshot_download("TinyGSM/TinyGSM", repo_type = "dataset", local_dir = raw, max_workers = 8,
                          allow_patterns = ["data/" + os.path.basename(p) for p in missing])
    print(f"download {time.time() - t:.0f}s", flush = True)

    jobs = [(p, k, a.parts, a.out, a.tokenizer) for p in paths for k in range(a.parts)]
    t, why = time.time(), Counter()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import multiprocessing as mp
    with mp.get_context().Pool(a.workers, initializer = setBlocked, initargs = (blockedGrams(),)) as pool:
        for i, w in enumerate(pool.imap_unordered(doPart, jobs)):
            why += w
            print(f"{i + 1}/{len(jobs)} parts, {time.time() - t:.0f}s, {dict(why)}", flush = True)
    json.dump(dict(why), open(f"{a.out}/stats.json", "w"), indent = 1)


if __name__ == "__main__":
    main()
