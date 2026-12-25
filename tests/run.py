"""Usage:  python tests/run.py            run all tests/test_*.py
          python tests/run.py dpo        only files whose name contains 'dpo'"""
import glob
import os
import subprocess
import sys
import time

here = os.path.dirname(os.path.abspath(__file__))
root = os.path.dirname(here)
pattern = sys.argv[1] if len(sys.argv) > 1 else ""
files = [f for f in sorted(glob.glob(os.path.join(here, "test_*.py"))) if pattern in os.path.basename(f)]
env = {**os.environ, "PYTHONUTF8": "1", "PYTHONPATH": os.pathsep.join(filter(None, [root, os.environ.get("PYTHONPATH")]))}

results = []
for f in files:
    name, t0 = os.path.basename(f), time.time()
    # the children write UTF-8 (model text can contain characters outside cp1252)
    p = subprocess.run([sys.executable, "-u", f], cwd = root, capture_output = True, text = True, encoding = "utf-8", errors = "replace", env = env)
    ok = p.returncode == 0
    skipped = ok and p.stdout.lstrip().startswith("SKIPPED")
    results.append(ok)
    print(f"{'SKIP' if skipped else 'PASS' if ok else 'FAIL'}  {name}  ({time.time() - t0:.0f}s)", flush = True)
    if not ok:                                  # show what went wrong: last lines of stdout and stderr
        print("   --- stdout (tail) ---\n" + "\n".join(p.stdout.splitlines()[-8:]))
        print("   --- stderr (tail) ---\n" + "\n".join(p.stderr.splitlines()[-15:]))

print(f"\n{sum(results)}/{len(results)} test files passed")
sys.exit(0 if results and all(results) else 1)
