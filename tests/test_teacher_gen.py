"""Checks of the parsing and of the block list: python tests/run.py teacher"""
import json
import os
import tempfile
from types import SimpleNamespace

import sys

if not all(os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_ext", f)) for f in ("SVAMP.json", "ASDiv.xml")):
    print("SKIPPED: needs data_ext/SVAMP.json and data_ext/ASDiv.xml")
    sys.exit(0)

from mathlm.fast import loadQuestions
from mathlm.mathsets import SETS
from mathlm.data.teacher import blockLists, cleanQuestion, isBlocked, merge, program, trainQuestions

p, v = program("Sure!\n```python\ncows = 4  # animals\n# note\nmilk = cows * 2.5\nresult = milk\n```\nDone")
assert v == 10 and "#" not in p and p.endswith("result = milk"), p
assert program("```python\nimport os\nresult = 1\n```") [1] in (None, 1) and program("no code here") == (None, None)
assert cleanQuestion("**Problem:** " + "Ann has 3 bags with 12 apples each and gives 5 apples away. " + "How many are left?").startswith("Ann")
assert cleanQuestion("Too short 3?") is None and cleanQuestion("A" * 80 + " 3 apples. How many? Why?") is None

lists = blockLists()
for name, f in SETS.items():                                     # every single evaluation question must be caught
    qs = [x["question"] for x in f()]
    assert all(isBlocked(q, lists) for q in qs), name
    swapped = ["".join("7" if c.isdigit() else c for c in q) for q in qs]
    assert all(isBlocked(q, lists) for q in swapped), name + " with other numbers"
for split in ("dev", "test"):
    assert all(isBlocked(q[10:-8], lists) for q in loadQuestions(split)[0]), split
seeds, dev = set(trainQuestions()[0]), {q[10:-8] for q in loadQuestions("dev")[0]}
assert not seeds & dev and len(seeds) > 6400

with tempfile.TemporaryDirectory() as d:
    svamp = SETS["svamp"]()[5]["question"]
    new = "A beekeeper fills 14 jars from each of 6 hives and drops 3 jars on the way home. How many jars does the beekeeper bring home?"
    open(f"{d}/a.jsonl", "w").writelines(json.dumps({"question": q, "gold": 81}) + "\n" for q in (new, svamp, new))
    merge(SimpleNamespace(files = [f"{d}/a.jsonl"], out = f"{d}/o.jsonl"))
    rows = [json.loads(l) for l in open(f"{d}/o.jsonl")]
    assert len(rows) == 1 and rows[0]["prompt"] == f"Question: {new}\nAnswer:"
print("teacher_gen: all checks passed")
