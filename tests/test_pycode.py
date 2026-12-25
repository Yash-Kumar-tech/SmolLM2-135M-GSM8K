"""Program interpreter and TinyGSM clean-up."""
from mathlm.pycode import codeCorrect, flattenProgram, runCode

assert runCode("a = 16 - 3 - 4\nresult = a * 2") == 18
assert runCode("x = 0\nfor i in range(3):\n    x += i\nresult = x") == 3
assert runCode("n = 0\nwhile n < 5:\n    n += 2\nresult = n if n > 5 else 0") == 6
assert runCode("result = math.ceil(7 / 2) + max(1, 2) + sum([1, 2])") == 9
assert runCode("a, b = 1, 2\nreturn a + b") == 3
for bad in ["result = __import__('os').getcwd()", "import os", "result = 10**10**10", "while True:\n    x = 1", "result = 'a'",
            "result = [0] * 10**9", "result = (1).real", "result = x", "x = 5", "result = 1/0", "result = (-8)**0.5",
            "x = 2\nfor i in range(900):\n    x = x * x\nresult = x", "result = 9" * 3, "def f(): pass", "result = open(1)",
            "result = " + "(" * 900 + "1" + ")" * 900]:
    assert runCode(bad) is None, bad
assert codeCorrect("result = 7.50", "7.5") and not codeCorrect("result = 7", "8") and not codeCorrect("result = 7", "x")
code = "import math\ndef f() -> int:\n    '''\n    Q?\n    '''\n    a = 2 # two\n    b = a*3\n    result = b\n    print(f'<<<{result}>>>')\n    # \n    return result\n"
assert flattenProgram(code) == "a = 2 # two\nb = a*3\nresult = b"
print("interpreter ok")
