import types

import torch
from mathlm.arith import equations, fmtNum, processScore, safeEval
from mathlm.common import completionMask, getModel, getTokenizer, reward
from mathlm.calculator import generateWithTool, makeToolCollate, splitToolSegments

tok = getTokenizer()

# 1. segmentation round-trips and splits at the calculator result
text = "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\nTotal 48+24 = <<48+24=72>>72\n#### 72<|endoftext|>"
segs = splitToolSegments(text)
assert "".join(t for t, _ in segs) == text
assert [t for t, tool in segs if tool] == ["24>>", "72>>"], segs
assert segs[0][0].endswith("<<48/2="), segs[0]
assert splitToolSegments("no tools here") == [("no tools here", False)]
print("PASS 1: splitToolSegments")

# 2. collate: loss mask is 1 exactly on model-written completion tokens, 0 on prompt and tool tokens
item = {"prompt": "Question: q?\nAnswer:", "completion": " " + text, "gold": "72"}
b = makeToolCollate(tok)([item])
ids, mask = b["ids"][0], b["mask"][0]            # mask[t] <-> target token ids[t+1]
sel = ids[1:][mask.bool()].tolist()
expected = []
for t, isTool in splitToolSegments(item["completion"]):
    if not isTool:
        expected += tok(t, add_special_tokens = False).input_ids
assert sel == expected, (tok.decode(sel), tok.decode(expected))
toolToks = sum(len(tok(t, add_special_tokens = False).input_ids) for t, isT in splitToolSegments(item["completion"]) if isT)
promptLen = len(tok(item["prompt"], add_special_tokens = False).input_ids)
assert int(mask.sum()) == len(ids) - promptLen - toolToks - 0, (int(mask.sum()), len(ids), promptLen, toolToks)
print("PASS 2: makeToolCollate masks prompt and tool tokens")

# 3. arithmetic helpers and the process reward
assert safeEval("2 x 2") == 4 and safeEval("(3+4)*2") == 14 and safeEval("1,000 - 5") == 995
assert safeEval("__import__('os')") is None and safeEval("2**9") is None and safeEval("") is None
assert fmtNum(24.0) == "24" and fmtNum(2.5) == "2.5" and fmtNum(1 / 3) == "0.3333"
assert [(e, v) for e, v, _ in equations("4*6=24 sides. Then 2 x 2 = 4 and 10/4 = 2.5; 7 = 7")] == [("4*6", 24.0), ("2 x 2", 4.0), ("10/4", 2.5)]
assert processScore("5 + 3 = 8 and 2 * 6 = 13") == (0.5, 2)
assert processScore("no equations") == (0.0, 0)
good, bad = "3 + 4 = 7\n#### 7", "3 + 4 = 8\n#### 8"
assert reward(good, "7") == 1.0 and reward(bad, "7") == 0.0                       # default unchanged
assert reward(good, "7", 0.5) == 1.5 and reward(bad, "7", 0.5) == 0.0             # wrong equation -> no step credit
assert reward("2 + 2 = 4\n#### 9", "7", 0.5) == 0.5                               # right step, wrong answer
assert reward("2 + 2 = 4 but no answer", "7", 0.5) == 0.0                         # no ####: no partial credit
print("PASS 3: arith helpers and process reward")

# 4. manual decoding loop == HF generate (greedy, left padding, different prompt lengths) when no tool fires
model = getModel(device = "cpu")
model.eval()
prompts = ["Question: Tom has two apples and buys three more. How many apples does he have?\nAnswer:", "Question: Hi?\nAnswer:"]
enc = tok(prompts, return_tensors = "pt", padding = True, add_special_tokens = False)
with torch.no_grad():
    ref = model.generate(**enc, max_new_tokens = 10, do_sample = False, pad_token_id = tok.pad_token_id)[:, enc.input_ids.shape[1]:]
mine = generateWithTool(model, tok, enc.input_ids, enc.attention_mask, maxNewTokens = 10, greedy = True)
got = mine["ids"][:, enc.input_ids.shape[1]:]
assert got.shape == ref.shape and (got == ref).all(), (tok.batch_decode(got), tok.batch_decode(ref))
assert mine["toolMask"].sum() == 0
print("PASS 4: generateWithTool matches HF generate:", repr(tok.decode(got[0])))

# 5. tool injection with a scripted model: the model writes `<<12*3=`, the tool must supply `36>>`
A = tok("Cost: 12*3 = <<12*3=", add_special_tokens = False).input_ids
T = tok("36>>", add_special_tokens = False).input_ids
C = tok(" 36 apples\n#### 36", add_special_tokens = False).input_ids
script = A + [tok.eos_token_id - 1] * len(T) + C + [tok.eos_token_id]    # filler is overridden by the injected tokens


class Scripted:
    device = torch.device("cpu")
    training = False

    def __init__(self):
        self.step = 0

    def __call__(self, input_ids, **kw):
        B = input_ids.shape[0]
        logits = torch.full((B, 1, len(tok)), -50.0)
        logits[:, 0, script[min(self.step, len(script) - 1)]] = 50.0
        self.step += 1
        return types.SimpleNamespace(logits = logits, past_key_values = None)


p = tok(["Question: x\nAnswer:"] * 2, return_tensors = "pt", padding = True, add_special_tokens = False)
res = generateWithTool(Scripted(), tok, p.input_ids, p.attention_mask, maxNewTokens = 40, greedy = True)
assert res["texts"][0] == "Cost: 12*3 = <<12*3=36>> 36 apples\n#### 36", repr(res["texts"][0])
tm = res["toolMask"][0].tolist()
assert tm == [0] * len(A) + [1] * len(T) + [0] * (len(tm) - len(A) - len(T)), tm
assert res["finished"] == [True, True]
print("PASS 5: tool result injected and masked:", repr(res["texts"][0]))
print("ALL CHECKS PASSED")
