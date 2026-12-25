"""Sampling engine against transformers' own greedy decoding (CPU, fp32)."""
import torch

from mathlm.common import getModel, getTokenizer
from mathlm.engine import Engine

torch.manual_seed(0)
torch.set_num_threads(4)
tok, model = getTokenizer(), getModel(device = "cpu").eval()
prompts = ["Question: Tom has 3 apples and buys 5 more. How many?\nAnswer:", "The capital of France is", "1, 2, 3, 4,",
           "Question: A long one about a farmer who sells 12 eggs every day for 3 weeks at 2 dollars each. Total?\nAnswer:",
           "def add(a, b):\n    return"]
eng = Engine(model, tok, slots = 3, maxLen = 128)            # 3 slots for 5 prompts: exercises refilling
_, got = eng.generate(prompts, temperature = 0, maxNew = 20, syncEvery = 4)
for p, g in zip(prompts, got):
    ids = tok(p, return_tensors = "pt", add_special_tokens = False).input_ids
    ref = model.generate(ids, max_new_tokens = 20, do_sample = False, pad_token_id = tok.pad_token_id)[0, ids.shape[1]:].tolist()
    assert g[0] == ref, (p, g[0], ref)
_, many = eng.generate(prompts[:2], n = 4, temperature = 1.0, maxNew = 12)
assert [len(m) for m in many] == [4, 4] and all(1 <= len(c) <= 12 for m in many for c in m)
assert len({tuple(c) for c in many[0]}) > 1
with torch.no_grad():
    model.model.layers[0].mlp.down_proj.weight.mul_(0)
eng.sync()
assert eng.w[0][8].abs().sum() == 0
print("engine ok")
