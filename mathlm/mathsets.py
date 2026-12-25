"""Math test sets other than GSM8K, for final evaluation only (never training, never a choice between checkpoints).

SVAMP: 1000 short problems with changed wording and distracting numbers (github.com/arkilpatel/SVAMP).
ASDiv: primary-school problems from many sources; only those with one numeric answer (github.com/chaochun/nlu-asdiv-dataset).
Files in data_ext/. Each item: question, gold (string), kind.
"""
import json
import os
import re
import xml.etree.ElementTree as ET

DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data_ext")


def join(body, question):
    """Some SVAMP bodies end without punctuation: '... If there is a discount of 25 dollars' + 'How much ...?'"""
    body, question = " ".join(body.split()), " ".join(question.split())
    if body and body[-1] not in ".,?!;:":
        body += "," if re.match(r"(if|when)\b", re.split(r"[.?!]\s+", body)[-1].lower()) else "."
    if body.endswith(",") and not re.match(r"I\b", question):
        question = question[0].lower() + question[1:]
    return f"{body} {question}".strip()


def svamp():
    rows = json.load(open(f"{DIR}/SVAMP.json", encoding = "utf-8"))
    return [{"question": join(r["Body"], r["Question"]), "gold": f"{r['Answer']:g}" if abs(r["Answer"]) < 1e5 else str(int(r["Answer"])),
             "kind": r["Type"].replace("Divison", "Division"), "ops": len(re.findall(r" [-+*/] ", r["Equation"]))} for r in rows]


def asdiv():
    out = []
    for p in ET.parse(f"{DIR}/ASDiv.xml").getroot().iter("Problem"):
        m = re.fullmatch(r"(-?\d[\d,]*(?:\.\d+)?)\s*(\([^;]*\))?", p.findtext("Answer").strip())
        if m:
            out.append({"question": join(p.findtext("Body") or "", p.findtext("Question")), "gold": m.group(1).replace(",", ""),
                        "kind": p.findtext("Solution-Type"), "grade": int(p.get("Grade")),
                        "ops": len(re.findall(r"(?<=[\d)])\s*[-+*/x]\s*(?=[\d(])", re.sub(r"\([^()\d]*\)", "", p.findtext("Formula")).split("=")[0]))
                        if ";" not in p.findtext("Formula") else p.findtext("Formula").count("=")})
    return out


SETS = {"svamp": svamp, "asdiv": asdiv}


def right(pred, gold):
    """Equal, or equal after rounding to the decimals of a rounded reference such as 3.333."""
    if pred is None:
        return False
    try:
        v = float(pred)
    except ValueError:
        return False
    d = len(gold.split(".")[1]) if "." in gold else 0
    return abs(v - float(gold)) < 1e-4 or (d >= 2 and abs(v - float(gold)) <= 0.5 * 10 ** -d + 1e-9)
