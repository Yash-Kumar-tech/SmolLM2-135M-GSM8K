"""Pool selection, answer scoring and the question drawer."""
import json
import os
import tempfile

import numpy as np

from mathlm.rl.fast_grpo import Drawer
from mathlm.data.rl_pool import score, usablePool

assert score([5.0, 5.00001, 7, 7, 7, None, 8], 5.0) == (2, 3)
assert score([None, None], 1.0) == (0, 0) and score([3.0], 3.0) == (1, 0)
with tempfile.TemporaryDirectory() as d:
    rows = [(0, 3), (1, 3), (1, 4), (4, 4), (6, 2), (7, 1), (8, 0), (3, 5)]
    with open(os.path.join(d, "a.jsonl"), "w") as fh:
        fh.writelines(json.dumps({"passes": p, "topWrong": w}) + "\n" for p, w in rows)
    kept, total = usablePool([os.path.join(d, "a.jsonl")])
assert total == 8 and [(r["passes"], r["topWrong"]) for r in kept] == [(1, 3), (4, 4), (6, 2)]
d = Drawer(10, np.random.default_rng(0))
seen = d.take(4) + d.take(4)
assert len(set(seen)) == 8 and len(set(d.take(4))) == 4 and Drawer(0, d.rng).take(0) == []
print("pool ok")
