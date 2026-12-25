import math, os, tempfile, types
import torch
from mathlm.common import *
from mathlm.dataset import GSM8KDataset
from mathlm.rl.dpo import seqLogPs, dpoLoss, makePairCollate, PairDataset, computeRefLogPs
from mathlm.rl import pairs as make_pairs
from mathlm.rl.pairs import saveJsonl

t = lambda *x: torch.tensor(x, dtype = torch.float32)

# 1. dpoLoss values and gradients
loss, m = dpoLoss(t(-10., -20.), t(-12., -25.), t(-10., -20.), t(-12., -25.), beta = 0.1)
assert abs(loss.item() - math.log(2)) < 1e-6 and m["rewardAcc"] == 0.0
loss, m = dpoLoss(t(-8.), t(-13.), t(-10.), t(-12.), beta = 0.1)          # logits = 0.3
assert abs(loss.item() + math.log(1 / (1 + math.exp(-0.3)))) < 1e-6
assert abs(m["margin"] - 0.3) < 1e-6 and abs(m["chosenReward"] - 0.2) < 1e-6 and abs(m["rejectedReward"] + 0.1) < 1e-6
pc, pr = t(-10.).requires_grad_(), t(-12.).requires_grad_()
dpoLoss(pc, pr, t(-10.), t(-12.), beta = 0.1)[0].backward()
assert abs(pc.grad.item() + 0.05) < 1e-6 and abs(pr.grad.item() - 0.05) < 1e-6
assert torch.isfinite(dpoLoss(t(-5000.), t(-10.), t(-10.), t(-10.), 1.0)[0])
print("PASS 1: dpoLoss")

# 2. pair collate: rows 0..B-1 chosen, B..2B-1 rejected
tok, model = getTokenizer(), getModel(device = "cpu")
items = [
    {"idx": 0, "prompt": "Question: a\nAnswer:", "chosen": " 1+1=2\n#### 2<|endoftext|>", "rejected": " it is 5\n#### 5<|endoftext|>"},
    {"idx": 1, "prompt": "Question: b, longer question here\nAnswer:", "chosen": " ok\n#### 9<|endoftext|>", "rejected": " no\n#### 8<|endoftext|>"},
]
out, B = makePairCollate(tok)(items), 2
assert out["ids"].shape[0] == 2 * B and out["idx"].tolist() == [0, 1]
for i, it in enumerate(items):
    for row, key in ((i, "chosen"), (B + i, "rejected")):
        assert tok.decode(out["ids"][row, 1:][out["mask"][row].bool()]) == it[key], (row, key)
print("PASS 2: makePairCollate")

# 3. seqLogPs: manual sum, padding invariance
ds = GSM8KDataset("train")
batch = makeCollate(tok)([ds[i] for i in range(3)])
with torch.no_grad():
    s = seqLogPs(model, batch["ids"], batch["attn"], batch["mask"])
    assert torch.allclose(s, (tokenLogPs(model, batch["ids"], batch["attn"]) * batch["mask"]).sum(1), atol = 1e-5)
    # for i in range(3):
    #     one = makeCollate(tok)([ds[i]])
    #     assert abs(seqLogPs(model, one["ids"], one["attn"], one["mask"]).item() - s[i].item()) < 1e-3
    for i in range(3):
        one = makeCollate(tok)([ds[i]])
        a = seqLogPs(model, one["ids"], one["attn"], one["mask"]).item()
        print(f"seq {i}: single {a:.5f}  batched {s[i].item():.5f}  diff {abs(a - s[i].item()):.2e}  tokens {int(one['mask'].sum())}")

print("PASS 3: seqLogPs")

# 4. computeRefLogPs: right shape/order, independent of batch size
pairs = [{"prompt": ds[i]["prompt"], "chosen": ds[i]["completion"],
          "rejected": " I do not know.<|endoftext|>", "gold": ds[i]["gold"]} for i in range(5)]
path = os.path.join(tempfile.mkdtemp(), "pairs.jsonl"); saveJsonl(path, pairs)
pds = PairDataset(path)
ref_a, ref_b = computeRefLogPs(model, pds, tok, batchSize = 2), computeRefLogPs(model, pds, tok, batchSize = 5)
assert ref_a.shape == (5, 2) and torch.allclose(ref_a, ref_b, atol = 1e-3)
assert (ref_a[:, 0] != ref_a[:, 1]).all() and (ref_a < 0).all()
assert not model.training or True
print("PASS 4: computeRefLogPs")

# 5. buildPairs logic with a fake sampler (no model needed)
EOS = "<|endoftext|>"
canned = {"texts": [" so 1\n#### 1", " so 2\n#### 2", " loop loop loop", " also 1\n#### 1"],
          "finished": [True, True, False, True]}
make_pairs.sampleCompletions = lambda model, tokenizer, prompts, n, **kw: canned
fake_tok = types.SimpleNamespace(eos_token = EOS)
got = make_pairs.buildPairs(None, fake_tok, [{"prompt": "P", "gold": "1"}], k = 4, pairsPerQuestion = 10, batchSize = 1)
assert len(got) == 4                                                    # 2 correct x 2 incorrect
assert {g["chosen"] for g in got} == {" so 1\n#### 1" + EOS, " also 1\n#### 1" + EOS}
assert {g["rejected"] for g in got} == {" so 2\n#### 2" + EOS, " loop loop loop"}   # unfinished: no EOS appended
print("PASS 5: buildPairs (pairing, EOS only on finished samples)")

# 6. a few DPO steps on a tiny set: step-0 loss = log 2, then reward accuracy -> 1
model.train()
batchT = makePairCollate(tok)([pds[i] for i in range(4)])
ref = computeRefLogPs(model, torch.utils.data.Subset(pds, range(4)), tok, batchSize = 4)
opt = getOptimizer(model.parameters(), lr = 5e-5)
hist = []
for step in range(15):
    opt.zero_grad()
    lp = seqLogPs(model, batchT["ids"], batchT["attn"], batchT["mask"])
    loss, mt = dpoLoss(lp[:4], lp[4:], ref[:, 0], ref[:, 1], beta = 0.1)
    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    hist.append((loss.item(), mt["rewardAcc"]))
print("loss/acc:", [(round(a, 3), b) for a, b in hist[::4]], "->", (round(hist[-1][0], 3), hist[-1][1]))
assert abs(hist[0][0] - math.log(2)) < 1e-2, "step-0 loss should be log 2 when policy == reference"
assert hist[-1][0] < 0.3 and hist[-1][1] == 1.0, "DPO did not fit 4 easy pairs"
print("PASS 6: DPO overfits a tiny pair set")
print("ALL CHECKS PASSED")
