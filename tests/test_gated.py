"""The gated reward must pay real derivations and give nothing to the exploits seen with the process/milestone rewards."""
from mathlm.arith import derivationChain, goldMilestones
from mathlm.common import reward

GOLD = "Eggs: 2*12 = <<2*12=24>>24\nUsed: 24-4 = <<24-4=20>>20\nMoney: 20*3 = <<20*3=60>>60\n#### 60"
M = goldMilestones(GOLD)


def r(text):
    return reward(text, "60", milestones = M, milestoneWeight = 0.3, gated = True)


assert M == [24.0, 20.0]
assert abs(r(GOLD) - 1.3) < 1e-9
assert r("2*12 = <<2*12=24>>24\n#### 60") == 0.0                      # easy step, then a guess
assert r("2*12 = <<2*12=24>>24\n24-60 = <<24-60=-36>>-36\n#### 60") == 0.0
assert r("60*1 = <<60*1=60>>60\n#### 60") == 0.0                      # identity is not a derivation
assert r("#### 60") == 0.0
wrong = r("2*12 = <<2*12=24>>24\n24+5 = <<24+5=29>>29\n#### 29")       # wrong, but used the first quantity
assert abs(wrong - 0.3 * 1 / 3) < 1e-9
assert r("2*12 = <<2*12=24>>24\n7+5 = <<7+5=12>>12\n#### 12") == 0.0   # computed and ignored: nothing
assert derivationChain("25/5 = <<25/5=5>>5\n#### 5") == [5.0]
assert derivationChain("40*.50 = <<40*.50=20>>20\n#### 20") == [20.0]
assert reward("#### 60", "60") == 1.0                                 # ungated behaviour unchanged
print("gated reward ok")
