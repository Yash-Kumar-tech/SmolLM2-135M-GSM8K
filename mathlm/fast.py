"""Shared pieces of the fast training path: fp16 forward passes, unpadded batches, program-based evaluation."""
import torch
import torch.nn.functional as F

from mathlm.pycode import codeCorrect, runCode


def buildModel(ckpt, device, randomInit = False):
    from mathlm.common import getModel
    model = getModel(ckpt, device = device)                # fp32 weights; the forward pass runs in fp16 (autocast)
    if randomInit:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_config(model.config).float().to(device)
    model.config.use_cache = False
    return model


def compileLayers(model):
    """Compile one decoder layer at a time. All 30 layers share the compiled code, so a new batch shape costs one layer's
    compile time instead of the whole model's; the default limit of 8 cached shapes would silently fall back to eager."""
    torch._dynamo.config.cache_size_limit = 128
    torch._dynamo.config.accumulated_cache_size_limit = 4096
    for layer in model.model.layers:
        layer.compile()


def padRight(seqs, width, device):
    ids = torch.zeros((len(seqs), width), dtype = torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.as_tensor(s, dtype = torch.long)
    return ids.pin_memory().to(device, non_blocking = True) if device.type == "cuda" else ids


def seqLogPs(model, ids, sel):
    """Log-probabilities of ids[:, 1:] where `sel` [B, T-1] is true, as a flat vector (row-major order).

    Sequences start at column 0 and are padded on the right, so a plain causal pass is exact without a padding mask;
    the vocabulary projection only runs at the selected positions."""
    with torch.autocast(ids.device.type, dtype = torch.float16, enabled = ids.device.type == "cuda"):
        h = model.model(input_ids = ids, use_cache = False).last_hidden_state[:, :-1][sel]
        logits = model.lm_head(h)
    return -F.cross_entropy(logits.float(), ids[:, 1:][sel], reduction = "none")


def roundUp(n, k):
    return (n + k - 1) // k * k


def tokenBudgetBatches(lens, budget, multiple = 32):
    """Group sequence indices by similar length so that rows x padded width <= budget. Longest first."""
    order = sorted(range(len(lens)), key = lambda i: -lens[i])
    out, cur, width = [], [], 0
    for i in order:
        w = width or roundUp(lens[i], multiple)
        if cur and (len(cur) + 1) * w > budget:
            out.append(cur)
            cur, w = [], roundUp(lens[i], multiple)
        cur.append(i)
        width = w
    return out + ([cur] if cur else [])


def loadQuestions(split):
    from mathlm.dataset import GSM8KDataset
    ds = GSM8KDataset(split = split)
    items = [ds[i] for i in range(len(ds))]
    return [x["prompt"] for x in items], [x["gold"] for x in items]


def evalCode(engine, prompts, golds, maxNew = 256):
    """Greedy accuracy, share of outputs that run, and per-question texts."""
    _, comps = engine.generate(prompts, temperature = 0, maxNew = maxNew)
    texts = [engine.decodeText(c[0]) for c in comps]
    ok = [codeCorrect(t, g) for t, g in zip(texts, golds)]
    return sum(ok) / len(ok), sum(runCode(t) is not None for t in texts) / len(ok), texts, ok
