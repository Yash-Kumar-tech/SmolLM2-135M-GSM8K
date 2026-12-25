import json
import re
from collections.abc import Iterable

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


NUM = r"-?\d[\d,]*\.?\d*"

def saveJsonl(path, rows):
    with open(path, "w", encoding = "utf-8") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)

def loadJsonl(path) -> list[dict]:
    with open(path, "r", encoding = "utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def getModel(
    checkpoint: str = "HuggingFaceTB/SmolLM2-135M",
    device: str = "cuda"
):
    # Explicit fp32: transformers 5.x otherwise loads the checkpoint's dtype (bf16 for SmolLM2),
    # which breaks small-lr AdamW updates and has no hardware support on a 2080 Ti / T4.
    # `dtype` is accepted by transformers >= 4.56 as well as 5.x.
    model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype = torch.float32).to(device) # type: ignore
    return model

def getTokenizer(
    checkpoint: str = "HuggingFaceTB/SmolLM2-135M",
):
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer

def getDataset(
    datasetId: str = "openai/gsm8k",
    split: str = "train",
):
    return load_dataset(
        datasetId,
        "main",
        split = split,
    )

def getOptimizer(
    parameters: Iterable[torch.Tensor],
    lr: float = 1e-5,
    weightDecay: float = 0.0
):
    parameters = list(parameters)
    fused = len(parameters) > 0 and all(p.is_cuda for p in parameters)
    return torch.optim.AdamW(
        parameters,
        lr = lr,
        weight_decay = weightDecay,
        fused = fused
    )

def tokenLogPs(
    model,
    ids,
    attn,
    mask = None
):
    positionIds = (attn.cumsum(1) - 1).clamp(min = 0)
    if mask is None:
        logits = model(
            input_ids = ids,
            attention_mask = attn,
            position_ids = positionIds
        ).logits[:, :-1]
        logPs = torch.log_softmax(logits.float(), dim = -1)
        return logPs.gather(2, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    # Only project to vocab at completion positions (skip prompt tokens)
    hidden = model.model(
        input_ids = ids,
        attention_mask = attn,
        position_ids = positionIds
    ).last_hidden_state[:, :-1]
    sel = mask.bool()
    lp = torch.log_softmax(
        model.lm_head(hidden[sel]).float(),
        -1
    ).gather(1, ids[:, 1:][sel].unsqueeze(-1)).squeeze(-1)
    out = torch.zeros(sel.shape, dtype = lp.dtype, device = lp.device)
    out[sel] = lp
    return out

def makeCollate(tokenizer):
    padId = tokenizer.pad_token_id

    def collate(batch):
        seqs, masks = [], []
        for item in batch:
            p = tokenizer(item["prompt"], add_special_tokens = False).input_ids
            c = tokenizer(item["completion"], add_special_tokens = False).input_ids
            seqs.append(p + c)
            masks.append([0] * len(p) + [1] * len(c))

        T = max(len(s) for s in seqs)
        ids = torch.full((len(batch), T), padId, dtype = torch.long)
        attn = torch.zeros(len(batch), T, dtype = torch.long)
        mask = torch.zeros(len(batch), T, dtype = torch.long)
        for i, (s, m) in enumerate(zip(seqs, masks)):
            ids[i, :len(s)] = torch.tensor(s)
            attn[i, :len(s)] = 1
            mask[i, :len(s)] = torch.tensor(m)

        return {
            "ids": ids,
            "attn": attn,
            "mask": mask[:, 1:],
            "gold": [b["gold"] for b in batch]
        }
    return collate

def makeSortedLoader(
    dataset: torch.utils.data.Dataset,
    tokenizer,
    batchSize: int = 64
): # Prompt-length sorted eval
    lens = [len(tokenizer(dataset[i]["prompt"], add_special_tokens=False).input_ids) for i in range(len(dataset))]
    order = sorted(range(len(dataset)), key = lens.__getitem__)
    return torch.utils.data.DataLoader(
        torch.utils.data.Subset(dataset, order),
        batch_size = batchSize,
        shuffle = False,
        collate_fn = makeEvalCollate(tokenizer)
    )

def extractAnswer(text):
    """Strict: must use the '#### <number>' format (same rule as the baseline)."""
    m = re.findall(r"####\s*\$?\s*(" + NUM + ")", text)
    return m[-1].replace(",", "").rstrip(".") if m else None

def isCorrect(pred, gold):
    try:
        return pred is not None and abs(float(pred) - float(gold)) < 1e-4
    except ValueError:
        return False

def makeEvalCollate(tokenizer):
    """"Prompts only, left-padded (tokenizer.padding_side must be 'left')."""
    def collate(batch):
        enc = tokenizer(
            [b['prompt'] for b in batch],
            return_tensors = 'pt',
            padding = True,
            add_special_tokens = False
        )
        return {
            "ids": enc.input_ids,
            "attn": enc.attention_mask,
            "gold": [b["gold"] for b in batch]
        }
    return collate

@torch.no_grad()
def evaluate(
    model,
    tokenizer,
    loader,
    maxNewTokens = 256,
    maxBatches = None
):
    model.eval()
    # Free training leftovers (stale grads, cached blocks) so the generation KV cache has room; every
    # training loop here calls optimizer.zero_grad() before the next backward, so dropping grads is safe.
    model.zero_grad(set_to_none = True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    correct = formatted = total = 0
    samples = []
    for i, batch in enumerate(loader):
        if maxBatches is not None and i >= maxBatches:
            break
        ids = batch['ids'].to(model.device)
        attn = batch['attn'].to(model.device)
        out = model.generate(
            input_ids = ids,
            attention_mask = attn,
            max_new_tokens = maxNewTokens,
            do_sample = False,
            pad_token_id = tokenizer.pad_token_id,
            eos_token_id = tokenizer.eos_token_id
        )
        texts = tokenizer.batch_decode(
            out[:, ids.shape[1]:],
            skip_special_tokens = True
        )
        for text, gold in zip(texts, batch["gold"]):
            text = text.split("Question:")[0]
            pred = extractAnswer(text)
            correct += isCorrect(pred, gold)
            formatted += pred is not None
            total += 1
            if len(samples) < 5:
                samples.append((text, gold))
    return {
        "acc": correct / total,
        "format": formatted / total,
        "n": total
    }, samples

def completionMask(
    completionIds,
    eosId
) -> torch.LongTensor:
    isEos = (completionIds == eosId).long()
    return ((isEos.cumsum(1) - isEos) == 0).long()

def sampleCompletions(
    model,
    tokenizer,
    prompts,
    n: int,
    temperature: float = 1.0,
    maxNewTokens: int = 256
) -> dict:
    wasTraining = model.training
    model.eval()

    try:
        with torch.no_grad():
            enc = tokenizer(
                prompts,
                return_tensors = "pt",
                padding = True,
                add_special_tokens = False
            )
            promptIds = enc.input_ids.to(model.device)
            promptAttn = enc.attention_mask.to(model.device)
            promptLen = promptIds.shape[1]

            ids = model.generate(
                input_ids = promptIds,
                attention_mask = promptAttn,
                max_new_tokens = maxNewTokens,
                do_sample = True,
                temperature = temperature,
                top_p = 1.0,
                top_k = 0,
                num_return_sequences = n,
                pad_token_id = tokenizer.pad_token_id,
                eos_token_id = tokenizer.eos_token_id,
            )

            completionIds = ids[:, promptLen:]
            compMask = completionMask(completionIds, tokenizer.eos_token_id)
            finished = (completionIds == tokenizer.eos_token_id).any(dim = 1).tolist()
            attn = torch.cat([promptAttn.repeat_interleave(n, dim = 0), compMask], dim = 1)
            texts = tokenizer.batch_decode(completionIds, skip_special_tokens = True)
    finally:
        if wasTraining:
            model.train()

    return {
        "texts": texts,
        "finished": finished,
        "ids": ids,
        "attn": attn,
        "compMask": compMask,
        "promptLen": promptLen
    }

def warmupCosine(optimizer, totalSteps, warmup, floor = 0.1):
    """Linear warm-up for `warmup` steps, then cosine decay to `floor` x the base learning rate."""
    import math

    def scale(step):
        if step < warmup:
            return (step + 1) / max(warmup, 1)
        t = min(1.0, (step - warmup) / max(totalSteps - warmup, 1))
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * t))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)

def reward(text, gold, processWeight: float = 0.0, milestones = None, milestoneWeight: float = 0.0,
           gated: bool = False) -> float:
    """1.0 for the right final answer. With processWeight > 0, add processWeight * (fraction of arithmetically valid
    `a op b = c` steps) for outputs that contain a final `####` answer: a dense signal when full-correct samples are rare.
    Steps are checked symbolically (arith.processScore); keep the weight well below 1 so correctness dominates."""
    from mathlm.arith import processScore
    text = text.split("Question:")[0]
    pred = extractAnswer(text)
    r = 1.0 if isCorrect(pred, gold) else 0.0
    if gated:
        # The answer only counts if it follows from the steps, and partial credit only goes to reference quantities
        # on that derivation (later ones weigh more). Closes the "one easy step, then guess" exploit.
        from mathlm.arith import chainMilestoneScore, derivationChain
        chain = derivationChain(text)
        if chain is None:
            return 0.0
        return r + milestoneWeight * chainMilestoneScore(chain, milestones)
    if processWeight > 0 and pred is not None:
        r += processWeight * processScore(text)[0]
    if milestoneWeight > 0 and milestones and pred is not None:
        from mathlm.arith import milestoneScore
        r += milestoneWeight * milestoneScore(text, milestones)   # dense credit for reproducing the reference's quantities
    return r
