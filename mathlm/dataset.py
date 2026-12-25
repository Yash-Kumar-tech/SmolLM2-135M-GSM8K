import torch
import re
import os
import json
from mathlm.common import getDataset

SPLIT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "split.json")
class GSM8KDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        split: str = "train",
        stripMarkers: bool = True,
        eos: str = "<|endoftext|>",
        splitFile = SPLIT_FILE
    ):
        self.ds = getDataset(
            datasetId = "openai/gsm8k",
            split = split if split != "dev" else "train"
        )

        if split == "test":
            self.indices = list(range(len(self.ds)))
        elif split in ("train", "dev"):
            with open(splitFile) as f:
                self.indices = json.load(f)["pool" if split == "train" else "dev"]
        else:
            raise ValueError("Unknown split")

        self.stripMarkers = stripMarkers
        self.split = split
        self.eos = eos

    def __len__(self):
        return len(self.indices)

    def __getitem__(
        self,
        idx: int
    ):
        entry = self.ds[self.indices[idx]]
        question = entry["question"]
        answer = entry["answer"]

        solution = answer   # raw reference with <<a=b>> markers (used for the milestone reward)
        if self.stripMarkers:
            answer = re.sub(r"<<.*?>>", "", answer)

        return {
            "prompt": f"Question: {question}\nAnswer:",
            "completion": f"{answer}{self.eos}",
            "gold": answer.split("####")[-1].strip().replace(',', ''),
            "solution": solution,
        }
