"""Sanity checks for dataset / collate / tokenLogPs / evaluate. Run: python tests/run.py basics"""
import torch
from torch.utils.data import DataLoader
from mathlm.dataset import GSM8KDataset
from mathlm.common import *

tok, model = getTokenizer(), getModel(device = "cpu")
print("model dtype:", next(model.parameters()).dtype)

# 1. splits
train, dev = GSM8KDataset("train"), GSM8KDataset("dev")
assert len(train) == 6469 and len(dev) == 1000, (len(train), len(dev))
assert not set(train.indices) & set(dev.indices), "train and dev overlap!"
print("PASS 1: split sizes 6469/1000, train and dev are disjoint")

# 2. training collate + mask
dl = DataLoader(train, batch_size = 4, collate_fn = makeCollate(tok))
b = next(iter(dl))
for i in range(4):
    m = b["mask"][i].bool()
    text = tok.decode(b["ids"][i, 1:][m])
    assert text.endswith("<|endoftext|>") and "####" in text, text
    assert tok.eos_token_id in b["ids"][i].tolist(), "EOS is not a single token"
print("PASS 2: masked tokens are the answer, end with a single EOS token")

# 3. tokenLogPs vs HF loss
labels = b["ids"].clone(); labels[:, 0] = -100
labels[:, 1:][b["mask"] == 0] = -100
with torch.no_grad():
    hf = model(b["ids"], attention_mask = b["attn"], labels = labels).loss
    lp = tokenLogPs(model, b["ids"], b["attn"])
    mine = -(lp * b["mask"]).sum() / b["mask"].sum()
assert abs(hf.item() - mine.item()) < 1e-4, (hf.item(), mine.item())
print(f"PASS 3: loss matches HF ({hf.item():.6f} vs {mine.item():.6f})")

# 4. answer extraction
assert extractAnswer("so 9*2 = 18\n#### 18") == "18"
assert extractAnswer("#### $1,234.50") == "1234.50"
assert extractAnswer("#### -7") == "-7"
assert extractAnswer("The answer is 18") is None          # strict: needs ####
assert extractAnswer("#### 5\n#### 6") == "6"             # last one wins
assert isCorrect("18", "18") and isCorrect("18.0", "18") and not isCorrect("19", "18")
assert not isCorrect(None, "18") and not isCorrect("abc", "18")
print("PASS 4: extractAnswer / isCorrect")

# 5. eval collate is LEFT padded
assert tok.padding_side == "left", "tokenizer.padding_side must be 'left' for generation"
edl = DataLoader(dev, batch_size = 4, shuffle = False, collate_fn = makeEvalCollate(tok))
eb = next(iter(edl))
assert (eb["attn"][:, -1] == 1).all(), "last position must be a real token in every row"
assert (eb["attn"].sum(1) < eb["attn"].shape[1]).any(), "expected at least one padded row"
print("PASS 5: eval batches are left-padded")

# 6. batched generation == single-prompt generation (catches padding / position-id bugs)
def gen(ids, attn, n = 30):
    with torch.no_grad():
        return model.generate(input_ids = ids, attention_mask = attn, max_new_tokens = n,
                              do_sample = False, pad_token_id = tok.pad_token_id)[:, ids.shape[1]:]
batched = gen(eb["ids"], eb["attn"])
for i in range(4):
    keep = eb["attn"][i].bool()
    single = gen(eb["ids"][i:i+1, keep], eb["attn"][i:i+1, keep])
    assert tok.decode(batched[i], skip_special_tokens = True) == tok.decode(single[0], skip_special_tokens = True), \
        f"row {i}: padded-batch output differs from single-prompt output"
print("PASS 6: batched generation matches single-prompt generation")

# 7. evaluate() smoke test on the untrained model
stats, samples = evaluate(model, tok, edl, maxNewTokens = 64, maxBatches = 2)
print("untrained model, 8 dev questions:", stats)
for text, gold in samples[:2]:
    print("  ", repr(text[:100]), "| gold:", gold)
assert stats["n"] == 8 and 0.0 <= stats["acc"] <= 1.0
print("PASS 7: evaluate() runs (expect acc ~0 for the untrained model)")

# 8. can the loop overfit one batch?
opt = getOptimizer(model.parameters(), lr = 1e-4)
model.train()
losses = []
for step in range(10):
    opt.zero_grad()
    l = -(tokenLogPs(model, b["ids"], b["attn"]) * b["mask"]).sum() / b["mask"].sum()
    l.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    losses.append(l.item())
print("losses on one batch:", [round(x, 3) for x in losses])
assert losses[-1] < losses[0] - 0.1, "loss did not go down: check optimizer / backward / mask"
print("PASS 8: loss decreases when training on a single batch")
print("ALL CHECKS PASSED")
