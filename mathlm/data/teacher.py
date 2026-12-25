"""New, harder GRPO questions written by a teacher LLM behind a llama.cpp server.

    python -m mathlm.data.teacher bakeoff --url URL --out FILE --n 150         # how often does the teacher solve GSM8K training questions?
    python -m mathlm.data.teacher write   --url URL --out FILE --minutes 60    # new questions, each solved three times
    python -m mathlm.data.teacher merge   --files A B ... --out questions.jsonl

write: the teacher sees three GSM8K *training pool* questions as examples (never dev, never a test set), a topic, a number of steps and
whether to include irrelevant numbers. It writes a question; it then solves it three times without seeing the earlier solutions.
A question is kept only if all three programs run and give the same non-negative number.
merge: drops duplicates and every question that shares a word 8-gram (numbers ignored) or all its words with GSM8K dev, GSM8K test, SVAMP
or ASDiv. Those four sets are read here for blocking only.
"""
import argparse
import json
import random
import re
import threading
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from mathlm.pycode import flattenProgram, runCode

TOPICS = """a bakery|a farm|a road trip|a school fundraiser|a library|saving and spending pocket money|a construction site|a sports season|a garden|
a restaurant kitchen|a train journey|renting out rooms|a clothing sale with discounts|a hospital ward|a fishing trip|a factory production line|
ages of family members|sharing food at a party|a bicycle repair shop|a zoo|mixing paint or drinks|a phone or data plan|a marathon training plan|
a print shop|a chess or video game score|a water tank filling and draining|a movie theatre|postage and parcels|a charity food drive|a music school|
harvesting fruit|a taxi or bus service|knitting and sewing|a swimming pool|a book club|a camping trip|a warehouse|a pet shelter|a gym membership|
a science fair|recycling cans and bottles|a wedding|a candle maker|a hotel|a ski resort|a car wash|a potter's workshop|electricity use at home|
overtime and wages|a school timetable|a flower shop|loans and repayments|a museum|a dairy|a carpenter|a street market|a relay race|a computer shop|
a beekeeper|a theatre play|a moving company|a coffee shop|collecting stamps or cards|a laundry|a boat trip""".replace("\n", "").split("|")

TWISTS = ["one quantity changes part of the way through", "a fraction or percentage of a remaining amount", "two people or groups are compared",
          "a unit has to be converted (minutes and hours, dozens, cm and m)", "the final amount is known and an earlier amount is asked for",
          "a cost, an income and the profit", "a rate per hour or per day over several days", "items come in packs that hold several each",
          "an amount is described relative to another one (twice as many, 5 fewer than)", "not everyone or everything is included in the final count"]

SOLVE = """Solve this maths word problem by writing a short Python program.
Rules: only assignments with plain arithmetic (+ - * / // %), one step per line, descriptive snake_case names, numbers written out from the problem. \
No functions, no prints, no comments, no imports. The last line must be `result = ...` with the final number.
Read carefully: some numbers in the problem may be irrelevant.
Reply with only the program in a ```python block.

Problem: {q}"""

WRITE = """Write one new maths word problem for 11 to 13 year olds.

Here are three examples of the general kind. Do not reuse their stories, names or numbers:
{shots}

Requirements for the new problem:
- Setting: {topic}.
- It must take exactly {k} calculation steps to solve.
- Use this idea: {twist}.
- {extra}
- State every needed fact clearly, so that there is exactly one correct answer, and that answer is a single non-negative number.
- Use realistic numbers that work out neatly. Ask exactly one question, at the end.
Reply with only the problem text, without a title, solution or answer."""

NEED = "Every number in the text is needed."
EXTRA = "Include {n} that sound relevant but are not needed for the answer. Do not point out that they are irrelevant."


class Client:
    def __init__(self, url, kwargs):
        self.url, self.kwargs, self.tokens, self.lock = url, kwargs, 0, threading.Lock()

    def ask(self, prompt, temperature, maxTokens):
        body = {"messages": [{"role": "user", "content": prompt}], "temperature": temperature, "top_p": 0.95, "max_tokens": maxTokens, **self.kwargs}
        req = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        for wait in (2, 10, 30, None):
            try:
                r = json.load(urllib.request.urlopen(req, timeout = 900))
                break
            except OSError:
                if wait is None:
                    raise
                time.sleep(wait)
        with self.lock:
            self.tokens += r["usage"]["completion_tokens"]
        return r["choices"][0]["message"].get("content") or "", r["choices"][0]["finish_reason"]


def program(text):
    """(program, value) from the teacher's reply, (None, None) if there is none that runs."""
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    code = m[-1] if m else text
    code = "\n".join(re.sub(r"\s+#.*$", "", l) for l in code.strip().splitlines() if l.strip() and not l.lstrip().startswith("#"))
    p = flattenProgram(code) or code
    v = runCode(p)
    return (p, v) if v is not None else (None, None)


def cleanQuestion(text):
    q = " ".join(text.replace("**", "").split())
    q = re.sub(r"^(?:Problem|Question|New problem)\s*:\s*", "", q, flags = re.I)
    ok = q.endswith("?") and 60 <= len(q) <= 900 and q.count("?") == 1 and re.search(r"\d", q) and "```" not in q
    return q if ok else None


def trainQuestions():
    from mathlm.fast import loadQuestions
    prompts, golds = loadQuestions("train")                      # the 6469 pool questions, no dev, no few-shot examples
    return [p[len("Question: "):-len("\nAnswer:")] for p in prompts], golds


def bakeoff(a, client):
    qs, golds = trainQuestions()
    pick, t = random.Random(1).sample(range(len(qs)), a.n), time.time()

    def one(i):
        text, end = client.ask(SOLVE.format(q = qs[i]), 0.0, a.maxTokens)
        p, v = program(text)
        return {"i": i, "gold": golds[i], "value": v, "right": v is not None and abs(v - float(golds[i])) < 1e-4, "end": end, "text": text}
    with ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one, pick))
    json.dump(rows, open(a.out, "w"), indent = 1)
    s = time.time() - t
    print(f"BAKEOFF {a.name}: {sum(r['right'] for r in rows)}/{len(rows)} right, {sum(r['value'] is None for r in rows)} no program, "
          f"{sum(r['end'] == 'length' for r in rows)} cut off, {client.tokens / len(rows):.0f} tokens each, {client.tokens / s:.0f} tok/s, {s:.0f}s", flush = True)


def writeAll(a, client):
    seeds, _ = trainQuestions()
    stop, why, lock, t = time.time() + a.minutes * 60, Counter(), threading.Lock(), time.time()
    fh = open(a.out, "a", encoding = "utf-8")

    def one(n):
        if time.time() > stop or why["kept"] >= a.n:
            return
        r = random.Random(f"{a.seed}-{n}")
        k, distract = r.choice([3, 4, 4, 5, 5, 6, 6, 7, 8]), r.choice([0, 0, 1, 1, 2, 3])
        ex = "\n".join(f"- {q}" for q in r.sample(seeds, 3))
        extra = EXTRA.format(n = f"{distract} number{'s' * (distract > 1)}") if distract else NEED
        text, _ = client.ask(WRITE.format(shots = ex, topic = r.choice(TOPICS), k = k, twist = r.choice(TWISTS), extra = extra), 1.0, 500)
        q, res = cleanQuestion(text), "bad question"
        if q:
            sols, res = [], "kept"
            for _ in range(3):
                p, v = program(client.ask(SOLVE.format(q = q), 0.7, a.maxTokens)[0])
                if v is None or v < 0 or (sols and abs(v - sols[0][1]) > 1e-4):
                    res = "no program" if v is None else "negative" if v < 0 else "answers differ"
                    break
                sols.append((p, v))
        with lock:
            why[res] += 1
            if res == "kept":
                fh.write(json.dumps({"question": q, "gold": sols[0][1], "programs": [p for p, _ in sols], "steps": k, "distract": distract,
                                     "by": a.name}) + "\n")
                fh.flush()
            if sum(why.values()) % 100 == 0:
                s = time.time() - t
                print(f"{s:.0f}s {dict(why)}, {client.tokens / s:.0f} tok/s, {why['kept'] / s * 3600:.0f} kept/h", flush = True)
    with ThreadPoolExecutor(a.workers) as ex:
        for f in [ex.submit(one, n) for n in range(a.start, a.start + 20 * a.n)]:
            f.result()
    s = time.time() - t
    print("WRITE DONE", a.name, dict(why), f"{s:.0f}s, {client.tokens / s:.0f} tok/s, {why['kept'] / s * 3600:.0f} kept/h", flush = True)


def blockLists():
    """Word 8-grams and whole word sequences of every evaluation set."""
    from mathlm.data.tinygsm import blockedGrams, grams, words
    from mathlm.mathsets import SETS
    blocked, exact = blockedGrams()                              # GSM8K dev and test
    for f in SETS.values():                                      # SVAMP, ASDiv
        for x in f():
            blocked |= grams(x["question"])
            exact.add(" ".join(words(x["question"])))
    return blocked, exact


def isBlocked(q, lists):
    from mathlm.data.tinygsm import grams, words
    return " ".join(words(q)) in lists[1] or not lists[0].isdisjoint(grams(q))


def merge(a):
    lists, seen, why, out = blockLists(), set(), Counter(), []
    from mathlm.data.tinygsm import words
    for f in a.files:
        for l in open(f, encoding = "utf-8"):
            r = json.loads(l)
            key = " ".join(words(r["question"]))
            res = "duplicate" if key in seen else "overlaps an evaluation set" if isBlocked(r["question"], lists) else "kept"
            seen.add(key)
            why[res] += 1
            if res == "kept":
                out.append({**r, "prompt": f"Question: {r['question']}\nAnswer:", "gold": float(r["gold"])})
    random.Random(0).shuffle(out)
    with open(a.out, "w", encoding = "utf-8") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in out)
    print("MERGE", dict(why), "->", a.out)


def cleanPool(a):
    """The same block list for an already scored pool (the TinyGSM questions of round 7)."""
    lists, why = blockLists(), Counter()
    with open(a.out, "w", encoding = "utf-8") as fh:
        for f in a.files:
            for l in open(f, encoding = "utf-8"):
                bad = isBlocked(json.loads(l)["prompt"][len("Question: "):-len("\nAnswer:")], lists)
                why["blocked" if bad else "kept"] += 1
                if not bad:
                    fh.write(l)
    print("CLEAN", dict(why), "->", a.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices = ["bakeoff", "write", "merge", "clean"])
    ap.add_argument("--url", default = "http://127.0.0.1:8080")
    ap.add_argument("--name", default = "teacher")
    ap.add_argument("--kwargs", default = "{}", help = "JSON added to every request, e.g. to switch thinking off")
    ap.add_argument("--out", required = True)
    ap.add_argument("--files", nargs = "*", default = [])
    ap.add_argument("--n", type = int, default = 150)
    ap.add_argument("--minutes", type = float, default = 60)
    ap.add_argument("--workers", type = int, default = 32)
    ap.add_argument("--maxTokens", type = int, default = 700)
    ap.add_argument("--seed", type = int, default = 0)
    ap.add_argument("--start", type = int, default = 0)
    a = ap.parse_args()
    if a.what in ("merge", "clean"):
        return merge(a) if a.what == "merge" else cleanPool(a)
    client = Client(a.url, json.loads(a.kwargs))
    bakeoff(a, client) if a.what == "bakeoff" else writeAll(a, client)


if __name__ == "__main__":
    main()
