import torch
from mathlm.common import *
from mathlm.dataset import GSM8KDataset
from mathlm.rl import grpo
from mathlm.rl.grpo import groupAdvantages, grpoLoss, completionLogPs, rolloutBatch

t = lambda *x: torch.tensor(x, dtype = torch.float32)

# 1. groupAdvantages
r = t(1., 0., 0., 0.,   0., 0., 0., 0.)                      # 2 prompts x G=4; second group is constant
a = groupAdvantages(r, 4, normalizeStd = False)
assert torch.allclose(a, t(.75, -.25, -.25, -.25, 0., 0., 0., 0.), atol = 1e-6), a
a = groupAdvantages(r, 4)
assert abs(a[0].item() - 1.5) < 0.02 or abs(a[0].item() - 1.732) < 0.02, a     # unbiased or population std
assert torch.isfinite(a).all() and (a[4:] == 0).all(), "constant group must give exactly 0, never NaN"
r2 = torch.rand(6 * 8)
a2 = groupAdvantages(r2, 8)
assert torch.allclose(a2.view(6, 8).mean(1), torch.zeros(6), atol = 1e-5)
assert torch.equal(torch.sign(a2.view(6, 8)), torch.sign(r2.view(6, 8) - r2.view(6, 8).mean(1, keepdim = True)))
print("PASS 1: groupAdvantages")

# 2. grpoLoss value, gradient, masking
lp = torch.zeros(2, 3, requires_grad = True)
mask = torch.tensor([[1, 1, 1], [1, 1, 0]])
loss, m = grpoLoss(lp, lp.detach().clone(), t(1., -2.), mask)
assert abs(loss.item() - 0.2) < 1e-6, loss.item()           # -(1*3 + -2*2)/5
loss.backward()
assert torch.allclose(lp.grad, torch.tensor([[-.2, -.2, -.2], [.4, .4, 0.]]), atol = 1e-6), lp.grad
print("PASS 2: grpoLoss value and gradient")

# 3. clipping (eps = 0.2)
ratios = torch.tensor([[1.5], [0.5], [1.5], [0.5]])
lp = torch.log(ratios).requires_grad_()
loss, m = grpoLoss(lp, torch.zeros(4, 1), t(1., 1., -1., -1.), torch.ones(4, 1, dtype = torch.long), clipEps = 0.2)
loss.backward()
assert torch.allclose(lp.grad.squeeze(1), torch.tensor([0., -0.5 / 4, 1.5 / 4, 0.]), atol = 1e-6), lp.grad
assert abs(m["clipFrac"] - 0.5) < 1e-6, m
print("PASS 3: clipping")

# 4. micro-batching does not change the objective
torch.manual_seed(0)
lp = torch.randn(6, 5, requires_grad = True)
old = lp.detach() + 0.05 * torch.randn(6, 5)
adv = torch.randn(6)
mask = (torch.rand(6, 5) > 0.3).long(); mask[:, 0] = 1
full, _ = grpoLoss(lp, old, adv, mask)
parts = sum(grpoLoss(lp[i:i+2], old[i:i+2], adv[i:i+2], mask[i:i+2], totalTokens = mask.sum())[0] for i in range(0, 6, 2))
assert abs(full.item() - parts.item()) < 1e-5, (full.item(), parts.item())
print("PASS 4: micro-batch losses sum to the full-batch loss")

# 5. rolloutBatch with a fake sampler
canned = {
    "texts": [" so\n#### 1", " so\n#### 2", " so\n#### 3", " so\n#### 1"] + [" so\n#### 9"] * 4,
    "finished": [True] * 8,
    "ids": torch.randint(0, 100, (8, 8)), "attn": torch.ones(8, 8, dtype = torch.long),
    "compMask": torch.ones(8, 5, dtype = torch.long), "promptLen": 3,
}
grpo.sampleCompletions = lambda model, tokenizer, prompts, n, **kw: canned
out = rolloutBatch(None, None, ["p0", "p1"], ["1", "5"], G = 4)
assert out["rewards"].tolist() == [1., 0., 0., 1., 0., 0., 0., 0.]
assert out["advantages"][0] > 0 and out["advantages"][1] < 0 and out["advantages"][3] > 0
assert (out["advantages"][4:] == 0).all()
assert out["ids"].shape[0] == out["advantages"].shape[0] == 8
print("PASS 5: rolloutBatch")

# 6. left-padded rollout logps == plain unpadded forward pass
tok, model = getTokenizer(), getModel(device = "cpu")
ds = GSM8KDataset("train")
prompts = [ds[i]["prompt"] for i in range(3)]
torch.manual_seed(0)
s = sampleCompletions(model, tok, prompts, n = 1, temperature = 1.0, maxNewTokens = 16)
P = s["promptLen"]
with torch.no_grad():
    cl = completionLogPs(model, s["ids"], s["attn"], P, s["compMask"])
    assert cl.shape == s["compMask"].shape
    for i in range(3):
        pi = s["ids"][i, :P][s["attn"][i, :P].bool()]
        ci = s["ids"][i, P:][s["compMask"][i].bool()]
        seq = torch.cat([pi, ci])[None]
        lpRef = tokenLogPs(model, seq, torch.ones_like(seq))[0, len(pi) - 1:]
        assert lpRef.shape[0] == len(ci)
        assert abs(lpRef.sum().item() - (cl[i] * s["compMask"][i]).sum().item()) < 1e-2, i
print("PASS 6: rollout logps match an unpadded forward pass")

# 7. a gradient step moves logps in the advantage's direction
model.train()
opt = getOptimizer(model.parameters(), lr = 3e-5)
s = sampleCompletions(model, tok, [prompts[0]], n = 4, temperature = 1.0, maxNewTokens = 16)
P, adv = s["promptLen"], t(1., -1., 1., -1.)
seqLp = lambda: (completionLogPs(model, s["ids"], s["attn"], P, s["compMask"]) * s["compMask"]).sum(1)
with torch.no_grad():
    before = seqLp()
for _ in range(3):
    opt.zero_grad()
    lp = completionLogPs(model, s["ids"], s["attn"], P, s["compMask"])
    loss, _ = grpoLoss(lp, lp.detach(), adv, s["compMask"])
    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
with torch.no_grad():
    delta = seqLp() - before
print("logp change per sample:", [round(x, 3) for x in delta.tolist()])
assert delta[[0, 2]].mean() > 0 > delta[[1, 3]].mean()
print("PASS 7: policy gradient direction")
print("ALL CHECKS PASSED")
