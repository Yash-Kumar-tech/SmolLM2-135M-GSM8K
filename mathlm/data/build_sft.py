"""Merge make_rft shards into (1) an SFT jsonl = gold solutions + up to --perQ distinct correct sampled solutions per
question (expert iteration data) and (2) a GRPO prompt-curriculum pool (questions with minPass <= nCorrect <= maxPass)."""
import argparse
import json
import random
import re

from mathlm.arith import derivationChain, equations
from mathlm.dataset import GSM8KDataset


def signature(text):
    """Two solutions are "the same" if they do the same calculations in the same order (wording ignored)."""
    eqs = tuple(e.replace(" ", "") for e, _, _ in equations(text))
    return eqs or re.sub(r"\s+", " ", text.replace("<|endoftext|>", "")).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shards", nargs = "+")
    ap.add_argument("--sftOut", default = "")
    ap.add_argument("--poolOut", default = "")
    ap.add_argument("--perQ", type = int, default = 2)
    ap.add_argument("--consistent", action = "store_true", help = "drop solutions whose answer does not follow from the steps")
    ap.add_argument("--minPass", type = int, default = 1)
    ap.add_argument("--maxPass", type = int, default = 6)
    a = ap.parse_args()
    rows = [json.loads(l) for f in a.shards for l in open(f, encoding = "utf-8")]
    byQ = {}                                                  # several files may cover the same question
    for r in rows:
        m = byQ.setdefault(r["qIdx"], {"n": 0, "nCorrect": 0, "correct": []})
        m["correct"] += r["correct"]
        if not r.get("hint"):                                 # hinted samples are SFT data only, not a pass rate
            m["n"] += r["n"]
            m["nCorrect"] += r["nCorrect"]
    print(f"{len(byQ)} questions, hit rate {sum(m['nCorrect'] > 0 for m in byQ.values()) / len(byQ):.1%}, "
          f"with a kept solution {sum(bool(m['correct']) for m in byQ.values()) / len(byQ):.1%}")
    if a.sftOut:
        ds = GSM8KDataset(split = "train", stripMarkers = False)
        rng = random.Random(0)
        out, nGold, nSamp, nQ, dropped = [], 0, 0, 0, 0
        for q in range(len(ds)):                              # every question keeps its gold solution
            out.append({"prompt": ds[q]["prompt"], "completion": ds[q]["completion"], "gold": ds[q]["gold"]})
            nGold += 1
        for q, m in sorted(byQ.items()):
            seen, uniq = {signature(ds[q]["completion"])}, []
            for t in m["correct"]:
                if a.consistent and derivationChain(t) is None:
                    dropped += 1
                    continue
                key = signature(t)
                if key not in seen:
                    seen.add(key)
                    uniq.append(t)
            rng.shuffle(uniq)
            nQ += bool(uniq[:a.perQ])
            for t in uniq[:a.perQ]:
                out.append({"prompt": ds[q]["prompt"], "completion": t.rstrip() + ds.eos, "gold": ds[q]["gold"]})
                nSamp += 1
        with open(a.sftOut, "w", encoding = "utf-8") as fh:
            fh.writelines(json.dumps(o) + "\n" for o in out)
        print(f"sft data: {nGold} gold + {nSamp} sampled ({nQ} questions, {dropped} inconsistent dropped) "
              f"= {len(out)} -> {a.sftOut}")
    if a.poolOut:
        pool = [q for q, m in byQ.items() if m["n"] and a.minPass <= m["nCorrect"] <= a.maxPass]
        with open(a.poolOut, "w", encoding = "utf-8") as fh:
            fh.writelines(json.dumps({"qIdx": q}) + "\n" for q in sorted(pool))
        print(f"curriculum pool: {len(pool)} questions with {a.minPass}..{a.maxPass} correct -> {a.poolOut}")


if __name__ == "__main__":
    main()
