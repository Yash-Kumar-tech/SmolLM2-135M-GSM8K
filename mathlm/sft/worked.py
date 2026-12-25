import torch
from mathlm.common import (
    getModel,
    getOptimizer,
    getTokenizer,
    makeCollate,
    makeSortedLoader,
    tokenLogPs,
    warmupCosine,
    evaluate
)
from mathlm.dataset import GSM8KDataset
from mathlm.calculator import makeToolCollate, evaluateTool
import argparse

MAX_EPOCHS = 3
torch.manual_seed(0)

class BucketSampler(torch.utils.data.Sampler):
    """Shuffled batches of similar-length items: less padding, same data per epoch."""
    def __init__(self, lens, batchSize, chunk = 50):
        self.lens, self.bs, self.chunk = lens, batchSize, chunk

    def __iter__(self):
        idx = torch.randperm(len(self.lens)).tolist()
        batches = []
        for i in range(0, len(idx), self.bs * self.chunk):
            c = sorted(idx[i: i + self.bs * self.chunk], key = self.lens.__getitem__)
            batches += [c[j: j + self.bs] for j in range(0, len(c), self.bs)]
        return iter([batches[k] for k in torch.randperm(len(batches)).tolist()])

    def __len__(self):
        return (len(self.lens) + self.bs - 1) // self.bs

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type = str,
        default = "./sftCkpts/"
    )
    parser.add_argument("--microBatch", type = int, default = 4)
    parser.add_argument("--init", type = str, default = "HuggingFaceTB/SmolLM2-135M", help = "starting checkpoint")
    parser.add_argument("--jsonl", type = str, default = "", help = "train on this prompt/completion jsonl instead of GSM8K")
    parser.add_argument("--epochs", type = int, default = MAX_EPOCHS)
    parser.add_argument("--lr", type = float, default = 1e-5)
    parser.add_argument("--tools", action = "store_true", help = "calculator format: keep <<..>> markers, mask tool tokens")
    parser.add_argument("--noEval", action = "store_true", help = "no dev eval; save a checkpoint after every epoch")
    parser.add_argument("--maxSteps", type = int, default = 0, help = "smoke tests: stop each epoch after N steps")
    parser.add_argument("--evalBatches", type = int, default = 0, help = "smoke tests: only N dev batches")
    parser.add_argument("--evalBatch", type = int, default = 96)
    parser.add_argument("--cosine", action = "store_true", help = "warm-up + cosine decay; also saves <out>/last")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = getModel(args.init, device = device)
    tokenizer = getTokenizer(args.init)

    if args.jsonl:
        from mathlm.common import loadJsonl
        class JsonlDataset(torch.utils.data.Dataset):
            def __init__(self, rows): self.rows = rows
            def __len__(self): return len(self.rows)
            def __getitem__(self, i): return self.rows[i]
        trainDataset = JsonlDataset(loadJsonl(args.jsonl))
    else:
        trainDataset = GSM8KDataset(stripMarkers = not args.tools)
    devDataset = GSM8KDataset(split = "dev", stripMarkers = not args.tools)

    lens = [len(trainDataset[i]["prompt"]) + len(trainDataset[i]["completion"]) for i in range(len(trainDataset))]
    trainDataloader = torch.utils.data.DataLoader(
        trainDataset,
        batch_sampler = BucketSampler(lens, 16),
        collate_fn = makeToolCollate(tokenizer) if args.tools else makeCollate(tokenizer),
    )
    devDataloader = makeSortedLoader(devDataset, tokenizer, args.evalBatch)
    _evalFn = evaluateTool if args.tools else evaluate
    evalFn = lambda m, t, l: _evalFn(m, t, l, maxBatches = args.evalBatches or None)

    optimizer = getOptimizer(
        parameters = model.parameters(),
        lr = args.lr
    )

    total = args.epochs * len(trainDataloader)
    scheduler = warmupCosine(optimizer, total, warmup = min(200, total // 10)) if args.cosine else None
    stepCount = 0
    bestAcc = 0.0
    for epoch in range(args.epochs):
        model.train()
        totalLoss, nBatches = torch.zeros((), device = device), 0
        for batch in trainDataloader:
            optimizer.zero_grad()
            ids = batch['ids']
            attn = batch['attn']
            mask = batch['mask']
            gold = batch['gold']
            if device != "cpu":
                ids = ids.to(device)
                attn = attn.to(device)
                mask = mask.to(device)

            # Micro-batches: same objective as one big batch (normalised by the full batch's token count),
            # but peak activation memory is bounded (needed on a 4 GB GPU).
            denom = mask.sum()
            loss = torch.zeros((), device = ids.device)
            for s in range(0, ids.shape[0], args.microBatch):
                sl = slice(s, s + args.microBatch)
                lp = tokenLogPs(model, ids[sl], attn[sl], mask[sl])
                part = -(lp * mask[sl]).sum() / denom
                part.backward()
                loss += part.detach()
            totalLoss += loss
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if scheduler:
                scheduler.step()
            stepCount += 1
            nBatches += 1

            if stepCount % 10 == 0:
                print(f"Step: {stepCount}, Loss: {loss:.5f}")
            if args.maxSteps and nBatches >= args.maxSteps:
                break
        print(f"Epoch: {epoch}, Epoch loss: {totalLoss.item() / nBatches} over {nBatches} batches")
        if args.noEval:
            model.save_pretrained(f"{args.out}/step_{stepCount}")
            tokenizer.save_pretrained(f"{args.out}/step_{stepCount}")
            print(f"Saved {args.out}/step_{stepCount}")
            continue
        # Test on dev set
        stats, samples = evalFn(model, tokenizer, devDataloader)
        print(f"Dev Acc: {stats['acc']:.3f}, Format: {stats['format']}")

        for text, gold in samples[:2]:
            print(repr(text), "| gold:", gold)

        if stats['acc'] > bestAcc:
            bestAcc = stats['acc']
            print(f"Saving checkpoint at step: {stepCount}")
            model.save_pretrained(f"{args.out}/step_{stepCount}")
            tokenizer.save_pretrained(f"{args.out}/step_{stepCount}")
    if args.cosine:
        model.save_pretrained(f"{args.out}/last")
        tokenizer.save_pretrained(f"{args.out}/last")
if __name__ == "__main__":
    main()
