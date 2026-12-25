"""The calculator inside Hugging Face generate (scripted logits) and the answer readers of the solver."""
import torch

from mathlm.calculator import CalculatorProcessor
from mathlm.common import getTokenizer
from mathlm.inference.solve import runFormat

tok = getTokenizer()
ids = torch.tensor([tok("Cost: <<12*3=", add_special_tokens = False).input_ids])
calc = CalculatorProcessor(tok)
for _ in range(len(tok("36>>", add_special_tokens = False).input_ids)):
    scores = calc(ids, torch.zeros(1, len(tok)))
    ids = torch.cat([ids, scores.argmax(1, keepdim = True)], 1)
assert tok.decode(ids[0]) == "Cost: <<12*3=36>>", repr(tok.decode(ids[0]))
assert torch.equal(calc(ids, torch.zeros(1, len(tok))), torch.zeros(1, len(tok))), "nothing left to force"
assert runFormat("tests") == "program"                                       # no run.json
print("ALL CHECKS PASSED")
