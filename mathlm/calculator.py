"""Calculator tool, in the original GSM8K annotation format.

A solution looks like   `Natalia sold 48/2 = <<48/2=24>>24 clips in May.`
  * the model writes   `... = <<48/2=`
  * the tool answers   `24>>`            <- injected, never sampled, never trained on (loss mask 0)
  * the model goes on  `24 clips in May.`
Training data keeps the markers (GSM8KDataset(stripMarkers=False)); the tool segments are masked out of the loss.
At generation time `generateWithTool` watches for `<<expr=` and force-feeds the result tokens.
"""
import re

import torch
from transformers import LogitsProcessor

from mathlm.arith import fmtNum, safeEval
from mathlm.common import completionMask, extractAnswer, isCorrect

TOOL_SPLIT = re.compile(r"(<<[^<>=\n]*=)([^<>\n]*>>)")
TRIGGER = re.compile(r"<<([^<>=\n]{1,80})=$")


def splitToolSegments(text: str):
    """[(segmentText, isTool)] ; model-written text includes the `<<expr=` part, the tool part is `result>>`."""
    out, pos = [], 0
    for m in TOOL_SPLIT.finditer(text):
        out.append((text[pos: m.end(1)], False))
        out.append((m.group(2), True))
        pos = m.end()
    out.append((text[pos:], False))
    return [(t, tool) for t, tool in out if t]


def makeToolCollate(tokenizer):
    """Like common.makeCollate but tool segments get loss-mask 0. Each segment is tokenised on its own, which is exactly
    how tokens arrive at inference time (sampled text, then the tool's tokens)."""
    padId = tokenizer.pad_token_id

    def collate(batch):
        seqs, masks = [], []
        for item in batch:
            p = tokenizer(item["prompt"], add_special_tokens = False).input_ids
            ids, m = list(p), [0] * len(p)
            for text, isTool in splitToolSegments(item["completion"]):
                t = tokenizer(text, add_special_tokens = False).input_ids
                ids += t
                m += [0 if isTool else 1] * len(t)
            seqs.append(ids)
            masks.append(m)
        T = max(len(s) for s in seqs)
        ids = torch.full((len(batch), T), padId, dtype = torch.long)
        attn = torch.zeros(len(batch), T, dtype = torch.long)
        mask = torch.zeros(len(batch), T, dtype = torch.long)
        for i, (s, m) in enumerate(zip(seqs, masks)):
            ids[i, :len(s)] = torch.tensor(s)
            attn[i, :len(s)] = 1
            mask[i, :len(s)] = torch.tensor(m)
        return {"ids": ids, "attn": attn, "mask": mask[:, 1:], "gold": [b["gold"] for b in batch]}
    return collate


def _eqTokenIds(tokenizer):
    cache = getattr(tokenizer, "_eqTokenIds", None)
    if cache is None:
        cache = {i for i in range(len(tokenizer)) if "=" in tokenizer.decode([i])}
        tokenizer._eqTokenIds = cache
    return cache


@torch.no_grad()
def generateWithTool(model, tokenizer, promptIds, promptAttn, temperature = 1.0, maxNewTokens = 256, greedy = False):
    """Batched decoding with calculator injection. Returns the same dict as common.sampleCompletions plus
    `toolMask` ([B, L], 1 where a token was injected by the tool)."""
    dev = promptIds.device
    B, P = promptIds.shape
    eosId, padId = tokenizer.eos_token_id, tokenizer.pad_token_id
    eqToks = _eqTokenIds(tokenizer)

    attn = promptAttn.clone()
    pos = (attn.cumsum(1) - 1).clamp(min = 0)
    out = model(input_ids = promptIds, attention_mask = attn, position_ids = pos, use_cache = True, logits_to_keep = 1)
    past, logits = out.past_key_values, out.logits[:, -1].float()
    nextPos = pos[:, -1:] + 1

    gen = torch.full((B, maxNewTokens), padId, dtype = torch.long, device = dev)
    toolMask = torch.zeros((B, maxNewTokens), dtype = torch.long, device = dev)
    done = torch.zeros(B, dtype = torch.bool, device = dev)
    queues = [[] for _ in range(B)]
    steps = 0
    for t in range(maxNewTokens):
        if greedy:
            tok = logits.argmax(-1)
        else:
            tok = torch.multinomial(torch.softmax(logits / temperature, -1), 1).squeeze(1)
        forced = torch.zeros(B, dtype = torch.bool)
        forcedToks = tok.clone()
        # injected tokens override whatever was sampled
        if any(queues):
            doneList = done.tolist()
            for i in range(B):
                if queues[i] and not doneList[i]:
                    forcedToks[i] = queues[i].pop(0)
                    forced[i] = True
        tok = torch.where(done, torch.full_like(tok, padId), forcedToks)
        gen[:, t] = tok
        toolMask[:, t] = forced.to(dev).long()
        done = done | (tok == eosId)
        steps = t + 1

        # tool trigger: a freshly *sampled* token that completes `<<expr=`
        sampled = (~forced.to(dev)) & (~done)
        if sampled.any():
            cand = sampled.nonzero().squeeze(1).tolist()
            tl = tok.tolist()
            for i in cand:
                if tl[i] in eqToks:
                    tail = tokenizer.decode(gen[i, max(0, t - 15): t + 1].tolist())
                    m = TRIGGER.search(tail)
                    if m:
                        v = safeEval(m.group(1))
                        if v is not None:
                            queues[i] = tokenizer(fmtNum(v) + ">>", add_special_tokens = False).input_ids
        if bool(done.all()) and not any(queues):
            break
        attn = torch.cat([attn, torch.ones((B, 1), dtype = attn.dtype, device = dev)], dim = 1)
        out = model(input_ids = tok[:, None], attention_mask = attn, position_ids = nextPos, past_key_values = past,
                    use_cache = True)
        past, logits = out.past_key_values, out.logits[:, -1].float()
        nextPos = nextPos + 1

    gen, toolMask = gen[:, :steps], toolMask[:, :steps]
    ids = torch.cat([promptIds, gen], dim = 1)
    compMask = completionMask(gen, eosId)
    finished = (gen == eosId).any(dim = 1).tolist()
    fullAttn = torch.cat([promptAttn, compMask], dim = 1)
    return {
        "texts": tokenizer.batch_decode(gen, skip_special_tokens = True),
        "finished": finished,
        "ids": ids,
        "attn": fullAttn,
        "compMask": compMask,
        "toolMask": toolMask * compMask,
        "promptLen": P,
    }


class Calculator:
    """The calculator for engine.Engine: same rule as generateWithTool, one instance per generate() call."""
    def __init__(self, tokenizer):
        self.tok, self.eq, self.ids, self.queue = tokenizer, _eqTokenIds(tokenizer), {}, {}

    def start(self, samples, first):
        for s, t in zip(samples, first):
            self.ids[s], self.queue[s] = [t], []

    def apply(self, nxt, samples):
        """nxt: the token picked in every slot; samples: which sample each slot works on (-1 = none)."""
        toks, changed = nxt.tolist(), False
        for b, s in enumerate(samples):
            if s < 0:
                continue
            ids, queue = self.ids[s], self.queue[s]
            if queue:
                toks[b], changed = queue.pop(0), True
                ids.append(toks[b])
                continue
            ids.append(toks[b])
            if toks[b] in self.eq:
                m = TRIGGER.search(self.tok.decode(ids[-16:]))
                v = safeEval(m.group(1)) if m else None
                if v is not None:
                    self.queue[s] = self.tok(fmtNum(v) + ">>", add_special_tokens = False).input_ids
        return torch.tensor(toks, device = nxt.device) if changed else nxt


def sampleCompletionsTool(model, tokenizer, prompts, n, temperature = 1.0, maxNewTokens = 256):
    """Drop-in for common.sampleCompletions (n samples per prompt, grouped by prompt) with the calculator."""
    wasTraining = model.training
    model.eval()
    try:
        enc = tokenizer(prompts, return_tensors = "pt", padding = True, add_special_tokens = False)
        ids = enc.input_ids.to(model.device).repeat_interleave(n, dim = 0)
        attn = enc.attention_mask.to(model.device).repeat_interleave(n, dim = 0)
        return generateWithTool(model, tokenizer, ids, attn, temperature, maxNewTokens)
    finally:
        if wasTraining:
            model.train()


@torch.no_grad()
def evaluateTool(model, tokenizer, loader, maxNewTokens = 256, maxBatches = None):
    """Greedy dev/test evaluation with the calculator; same return format as common.evaluate."""
    model.eval()
    model.zero_grad(set_to_none = True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    correct = formatted = total = 0
    samples = []
    for i, batch in enumerate(loader):
        if maxBatches is not None and i >= maxBatches:
            break
        out = generateWithTool(model, tokenizer, batch["ids"].to(model.device), batch["attn"].to(model.device),
                               maxNewTokens = maxNewTokens, greedy = True)
        for text, gold in zip(out["texts"], batch["gold"]):
            text = text.split("Question:")[0]
            pred = extractAnswer(text)
            correct += isCorrect(pred, gold)
            formatted += pred is not None
            total += 1
            if len(samples) < 5:
                samples.append((text, gold))
    return {"acc": correct / total, "format": formatted / total, "n": total}, samples


class CalculatorProcessor(LogitsProcessor):
    """The same calculator for Hugging Face `generate` (logits_processor=[CalculatorProcessor(tok)]); one instance per call."""
    def __init__(self, tokenizer):
        self.tok, self.eq, self.queue = tokenizer, _eqTokenIds(tokenizer), {}

    def __call__(self, ids, scores):
        for row, last in enumerate(ids[:, -1].tolist()):
            queue = self.queue.get(row)
            if not queue and last in self.eq:
                m = TRIGGER.search(self.tok.decode(ids[row, -16:]))
                v = safeEval(m.group(1)) if m else None
                if v is not None:
                    queue = self.queue[row] = self.tok(fmtNum(v) + ">>", add_special_tokens = False).input_ids
            if queue:
                forced = torch.full_like(scores[row], float("-inf"))
                forced[queue.pop(0)] = 0
                scores[row] = forced
        return scores
