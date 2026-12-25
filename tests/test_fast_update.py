"""The fast loss path must equal the original one: same log-probs, same GRPO gradients (CPU, fp32)."""
import copy

import numpy as np
import torch

from mathlm.common import getModel, getTokenizer, tokenLogPs
from mathlm.fast import padRight, seqLogPs, tokenBudgetBatches
from mathlm.rl.fast_grpo import update
from mathlm.sft.programs import microBatches
from mathlm.rl.grpo import groupAdvantages, grpoLoss

torch.set_num_threads(4)
b = tokenBudgetBatches([100, 5, 60, 33, 33, 200], 256)
assert sorted(sum(b, [])) == list(range(6)) and b[0] == [5]
lens = np.random.default_rng(0).integers(40, 300, 5000)
mbs = microBatches(lens, 4096, np.random.default_rng(1), window = 2000)
assert sorted(np.concatenate([r for _, r in mbs]).tolist()) == list(range(5000))
assert all(lens[r].max() <= w and len(r) * w <= 4096 for w, r in mbs)

tok, model = getTokenizer(), getModel(device = "cpu")
texts = [("Question: 2 plus 3?\nAnswer:", "\nresult = 2 + 3"), ("Question: 2 plus 3?\nAnswer:", "\na = 9\nresult = a"),
         ("Question: Ten minus four, then double it?\nAnswer:", "\nresult = (10 - 4) * 2"),
         ("Question: Ten minus four, then double it?\nAnswer:", "\nresult = 10")]
P, C = ([tok(t[k], add_special_tokens = False).input_ids for t in texts] for k in (0, 1))
seqs, plens = [p + c for p, c in zip(P, C)], [len(p) for p in P]
T = max(map(len, seqs))
ids = padRight(seqs, T, torch.device("cpu"))
attn = torch.tensor([[1] * len(s) + [0] * (T - len(s)) for s in seqs])
mask = torch.tensor([[0] * (p - 1) + [1] * (len(s) - p) + [0] * (T - len(s)) for s, p in zip(seqs, plens)])
with torch.no_grad():
    ref, fast = tokenLogPs(model, ids, attn, mask)[mask.bool()], seqLogPs(model, ids, mask.bool())
assert torch.allclose(ref, fast, atol = 2e-4), (ref - fast).abs().max()

adv = groupAdvantages(torch.tensor([1., 0., 1., 0.]), 2)
other = copy.deepcopy(model)
lp = tokenLogPs(other, ids, attn, mask)
grpoLoss(lp, lp.detach(), adv, mask, totalTokens = mask.sum())[0].backward()
torch.nn.utils.clip_grad_norm_(other.parameters(), 1.0)
opt = torch.optim.SGD(model.parameters(), lr = 0.0)
update(model, opt, torch.amp.GradScaler("cpu", enabled = False), seqs, plens, adv, budget = 64)
for (n, x), y in zip(model.named_parameters(), other.parameters()):
    assert torch.allclose(x.grad, y.grad, atol = 1e-4, rtol = 1e-2), (n, (x.grad - y.grad).abs().max())
print("fast loss and GRPO update ok")
