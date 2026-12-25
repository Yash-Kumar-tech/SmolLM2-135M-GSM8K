import argparse

import torch
from mathlm.common import (
    evaluate,
    getModel,
    getOptimizer,
    getTokenizer,
    makeCollate,
    makeSortedLoader,
    reward,
    tokenLogPs,
)
from mathlm.dataset import GSM8KDataset
from mathlm.common import loadJsonl


class PairDataset(torch.utils.data.Dataset):
    def __init__(self, path: str):
        self.rows = loadJsonl(path)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        return {
            "idx": idx,
            "prompt": row["prompt"],
            "chosen": row["chosen"],
            "rejected": row["rejected"]
        }

def makePairCollate(tokenizer):
    baseCollate = makeCollate(tokenizer)

    def collate(batch):
        chosenItems = [{
            "prompt": b["prompt"],
            "completion": b["chosen"],
            "gold": ""
        } for b in batch]
        rejectedItems = [{
            "prompt": b["prompt"],
            "completion": b["rejected"],
            "gold": ""
        } for b in batch]
        out = baseCollate(chosenItems + rejectedItems)
        return {
            "ids": out["ids"],
            "attn": out["attn"],
            "mask": out["mask"],
            "idx": torch.tensor([b["idx"] for b in batch], dtype = torch.long)
        }
    return collate

def seqLogPs(model, ids, attn, mask) -> torch.Tensor:
    return (tokenLogPs(model, ids, attn, mask) * mask).sum(1)

@torch.no_grad()
def computeRefLogPs(model, dataset, tokenizer, batchSize: int = 16) -> torch.Tensor:
    wasTraining = model.training
    model.eval()
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size = batchSize,
        shuffle = False,
        collate_fn = makePairCollate(tokenizer),
    )
    refLogPs = torch.empty((len(dataset), 2), dtype = torch.float32)
    try:
        for batch in loader:
            ids = batch["ids"].to(model.device)
            attn = batch["attn"].to(model.device)
            mask = batch["mask"].to(model.device)
            lp = seqLogPs(model, ids, attn, mask)
            B = len(batch["idx"])
            refLogPs[batch["idx"], 0] = lp[:B].cpu()
            refLogPs[batch["idx"], 1] = lp[B:].cpu()
    finally:
        if wasTraining:
            model.train()
    return refLogPs

def dpoLoss(pc, pr, rc, rr, beta: float):
    chosenReward = beta * (pc - rc)
    rejectedReward = beta * (pr - rr)
    logits = chosenReward - rejectedReward
    loss = -torch.nn.functional.logsigmoid(logits).mean()
    metrics = {
        "rewardAcc": (logits > 0).float().mean().item(),
        "margin": logits.mean().item(),
        "chosenReward": chosenReward.mean().item(),
        "rejectedReward": rejectedReward.mean().item()
    }
    return loss, metrics

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type = str, required = True, help = "Path to SFT checkpoint")
    parser.add_argument("--pairs", type = str, default = "pairs.jsonl")
    parser.add_argument("--out", type = str, default = "./dpoCkpts/")
    parser.add_argument("--beta", type = float, default = 0.1)
    parser.add_argument("--lr", type = float, default = 5e-7)
    parser.add_argument("--batchSize", type = int, default = 8)
    parser.add_argument("--epochs", type = int, default = 3)
    parser.add_argument("--microBatch", type = int, default = 2, help = "pairs per forward/backward (4 GB GPU: 2)")
    parser.add_argument("--evalBatch", type = int, default = 96, help = "dev questions per batch; lower it on small GPUs")
    args = parser.parse_args()

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = getModel(checkpoint = args.ckpt, device = device)
    tokenizer = getTokenizer(checkpoint = args.ckpt)

    pairDataset = PairDataset(args.pairs)
    devDataset = GSM8KDataset(split = "dev")

    refLogPs = computeRefLogPs(
        model,
        pairDataset,
        tokenizer,
        batchSize = 8  # 16 sequences; the masked logits are ~1.5 GB at 64 sequences, too much for 4 GB
    )
    trainDataloader = torch.utils.data.DataLoader(
        pairDataset,
        batch_size = args.batchSize,
        shuffle = True,
        collate_fn = makePairCollate(tokenizer),
    )
    devDataloader = makeSortedLoader(devDataset, tokenizer, args.evalBatch)

    optimizer = getOptimizer(model.parameters(), lr = args.lr)

    stepCount = 0
    for epoch in range(args.epochs):
        model.train()
        for batch in trainDataloader:
            optimizer.zero_grad()
            ids = batch["ids"].to(device)
            attn = batch["attn"].to(device)
            mask = batch["mask"].to(device)

            B = len(batch["idx"])
            ref = refLogPs[batch["idx"]].to(device)
            rc, rr = ref[:, 0], ref[:, 1]

            # Micro-batches of pairs (grad accumulation): same objective as one batch of B pairs
            # (each pair's loss is independent, the batch loss is their mean), bounded activation memory.
            loss = torch.zeros((), device = device)
            metrics = {k: 0.0 for k in ("rewardAcc", "margin", "chosenReward", "rejectedReward")}
            for s in range(0, B, args.microBatch):
                e = min(s + args.microBatch, B)
                rows = torch.cat([torch.arange(s, e), torch.arange(B + s, B + e)]).to(device)
                lp = seqLogPs(model, ids[rows], attn[rows], mask[rows])
                n = e - s
                part, m = dpoLoss(lp[:n], lp[n:], rc[s:e], rr[s:e], args.beta)
                (part * n / B).backward()
                loss += part.detach() * n / B
                for k in metrics:
                    metrics[k] += m[k] * n / B
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            stepCount += 1

            if stepCount % 10 == 0:
                print(
                    f"Step: {stepCount}, Loss: {loss.item():.4f}, "
                    f"Acc: {metrics['rewardAcc']:.3f}, Margin: {metrics['margin']:.4f} "
                    f"rc: {metrics['chosenReward']:.4f}, rr: {metrics['rejectedReward']:.4f}"
                )
        stats, samples = evaluate(model, tokenizer, devDataloader)
        print(f"Epoch: {epoch}, Dev Acc: {stats['acc']:.3f}, Format: {stats['format']:.3f}")
        for text, gold in samples[:2]:
            print(repr(text), ", gold; ", gold)
        ckptDir = f"{args.out}/step_{stepCount}"
        print(f"Saving checkpoint to {ckptDir}")
        model.save_pretrained(ckptDir)
        tokenizer.save_pretrained(ckptDir)

if __name__ == "__main__":
    main()
