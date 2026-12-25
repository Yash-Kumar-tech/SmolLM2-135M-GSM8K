"""Solve a math word problem with one of the released models.

    python -m mathlm.inference.solve "A baker makes 4 trays of 12 buns and sells 30. How many are left?"
    python -m mathlm.inference.solve "..." --model path/to/checkpoint --format steps           # your own checkpoint

The released model writes a Python program that pycode runs. Checkpoints you train with the round 1-4 scripts write a worked solution
ending in `#### answer` (--format steps), or call a calculator as they go (--format calc). One greedy sample, no voting.
"""
import argparse
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mathlm.calculator import CalculatorProcessor
from mathlm.common import extractAnswer
from mathlm.pycode import runCode

REPO = "Yash03813/SmolLM2-135M-GSM8K"
FORMATS = ("program", "steps", "calc")


def runFormat(model):
    """The `format` in the model's run.json; "program" when there is none."""
    if os.path.isdir(model):
        path = os.path.join(model, "run.json")
        path = path if os.path.exists(path) else None
    else:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import EntryNotFoundError
        try:
            path = hf_hub_download(model, "run.json")
        except EntryNotFoundError:
            path = None
    return json.load(open(path, encoding = "utf-8"))["format"] if path else "program"


class Solver:
    def __init__(self, model = REPO, fmt = None, device = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.format = fmt or runFormat(model)
        self.tok = AutoTokenizer.from_pretrained(model)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype = dtype).to(self.device).eval()

    @torch.inference_mode()
    def __call__(self, question, maxNewTokens = 256):
        """(what the model wrote, its answer or None)"""
        ids = self.tok(f"Question: {question}\nAnswer:", return_tensors = "pt").input_ids.to(self.device)
        calc = [CalculatorProcessor(self.tok)] if self.format == "calc" else []
        out = self.model.generate(ids, attention_mask = torch.ones_like(ids), max_new_tokens = maxNewTokens, do_sample = False,
                                  pad_token_id = self.tok.eos_token_id, logits_processor = calc)
        text = self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens = True).split("Question:")[0]
        return text, (runCode(text) if self.format == "program" else extractAnswer(text))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("questions", nargs = "*", help = "leave empty to type them one by one")
    ap.add_argument("--model", default = REPO, help = "Hugging Face repository or local folder")
    ap.add_argument("--format", choices = FORMATS, help = "default: read from run.json")
    a = ap.parse_args()
    solver = Solver(a.model, a.format)

    def show(q):
        text, answer = solver(q)
        print(f"{text.strip()}\n=> {answer if answer is not None else 'no answer'}")

    for q in a.questions:
        show(q)
    while not a.questions:
        try:
            q = input("\nQuestion (empty to quit): ").strip()
        except EOFError:
            break
        if not q:
            break
        show(q)


if __name__ == "__main__":
    main()
