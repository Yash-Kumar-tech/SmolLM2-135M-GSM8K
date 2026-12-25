"""Milestone reward: reference intermediates, validity requirement, anti-gaming, gating on '####'."""
from mathlm.arith import goldMilestones, milestoneScore
from mathlm.common import reward

SOL = "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\nIn total <<48+24=72>>72 clips.\n#### 72"
SOL3 = "a <<2*3=6>>6 b <<6+4=10>>10 c <<10*2=20>>20 d <<20-5=15>>15\n#### 15"


def test_gold():
    assert goldMilestones(SOL) == [24.0]                       # last step (= final answer) dropped
    assert goldMilestones(SOL3) == [6.0, 10.0, 20.0]
    assert goldMilestones("no markers #### 5") == []


def test_score():
    m = goldMilestones(SOL3)
    assert milestoneScore("<<2*3=6>>6 <<6+4=10>>10 <<10*2=20>>20 #### 15", m) == 1.0
    assert abs(milestoneScore("2*3=6 then 6+4=10 so #### 3", m) - 2 / 3) < 1e-9
    assert milestoneScore("2*3=7 and 6+4=11 #### 3", m) == 0.0   # invalid arithmetic earns nothing
    assert milestoneScore("1+1=2 2+2=4 3+3=6 #### 3", m) == 1 / 3  # trivial equations only hit the quantity 6
    assert milestoneScore("anything", []) == 0.0


def test_gate_and_weight():
    m = goldMilestones(SOL3)
    t = "2*3=6 6+4=10 #### 12"
    assert reward(t, "15", 0.0, m, 0.0) == 0.0
    assert abs(reward(t, "15", 0.0, m, 0.3) - 0.2) < 1e-9
    assert reward("2*3=6 6+4=10 no answer", "15", 0.0, m, 0.3) == 0.0   # needs a final answer
    assert reward("2*3=6 6+4=10 10*2=20 20-5=15 #### 15", "15", 0.0, m, 0.3) == 1.3
    assert reward("#### 15", "15") == 1.0


if __name__ == "__main__":
    test_gold(); test_score(); test_gate_and_weight(); print("ok")
