import torch
from mathlm.common import *
from mathlm.dataset import GSM8KDataset

# 1. completionMask
c = torch.tensor([[5, 6, 9, 9, 9],     # EOS at 2
                  [5, 6, 7, 8, 4],     # no EOS
                  [9, 9, 9, 9, 9],     # EOS at 0
                  [5, 9, 7, 9, 9]])    # first EOS at 1; later tokens masked
expected = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0], [1, 1, 0, 0, 0]])
m = completionMask(c, 9)
assert torch.equal(m, expected), m
assert m.dtype == torch.long
print("PASS 1: completionMask")

# 2. reward
assert reward("so 2+2=4\n#### 4", "4") == 1.0
assert reward("#### 5", "4") == 0.0
assert reward("the answer is 4", "4") == 0.0     # strict format
assert reward("", "4") == 0.0
assert reward("#### 4\nQuestion: next one\n#### 99", "4") == 1.0   # cut at 'Question:'
print("PASS 2: reward")

# 3. sampleCompletions
tok, model = getTokenizer(), getModel(device = "cpu")
ds = GSM8KDataset("train")
prompts = [ds[i]["prompt"] for i in range(3)]
n, T = 4, 24
torch.manual_seed(0)
model.train()
out = sampleCompletions(model, tok, prompts, n = n, temperature = 1.0, maxNewTokens = T)
assert model.training, "sampleCompletions must restore the previous train/eval mode"
N, P = len(prompts) * n, out["promptLen"]
assert len(out["texts"]) == N and len(out["finished"]) == N
assert out["ids"].shape[0] == N and out["ids"].shape[1] == P + out["compMask"].shape[1]
assert out["attn"].shape == out["ids"].shape
assert not out["ids"].requires_grad

eos = tok.eos_token_id
for i in range(N):
    # group order: n consecutive samples per prompt
    assert tok.decode(out["ids"][i, :P], skip_special_tokens = True).strip() == prompts[i // n].strip(), i
    comp = out["ids"][i, P:]
    keep = out["compMask"][i].bool()
    assert tok.decode(comp[keep], skip_special_tokens = True) == out["texts"][i], i       # text == masked tokens
    assert bool(out["finished"][i]) == bool((comp == eos).any()), i                      # finished <=> emitted EOS
assert torch.equal(out["attn"][:, P:], out["compMask"]), "completion part of attn must be the completion mask"
assert out["attn"][:, :P].sum() > 0
assert len(set(out["texts"][:n])) > 1, "T=1 samples of one prompt should differ"
print("PASS 3: sampleCompletions (shapes, order, mask, finished, train mode restored)")

# 4. the sampled sequences work with tokenLogPs, with the mask aligned
lp = tokenLogPs(model, out["ids"], out["attn"])
assert lp.shape == (N, P + out["compMask"].shape[1] - 1)
mask = out["compMask"].new_zeros(lp.shape); mask[:, P - 1:] = out["compMask"]   # position t <-> token t+1
seqLp = (lp * mask).sum(1)
assert torch.isfinite(seqLp).all() and (seqLp < 0).all()
print("PASS 4: tokenLogPs on sampled sequences, mean seq logp", seqLp.mean().item())
print("ALL CHECKS PASSED")
