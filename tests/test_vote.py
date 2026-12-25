"""Majority voting over sampled answers."""
from mathlm.evaluate.programs import voteOf

assert voteOf([None, None]) is None
assert voteOf([3.0, 5.0, 5.0, None]) == 5.0
assert voteOf([3.0, 5.0]) == 3.0                       # tie: the answer sampled first
assert voteOf([2.00001, 2.00002, 7.0]) == 2.0          # equal after rounding
print("ALL CHECKS PASSED")
