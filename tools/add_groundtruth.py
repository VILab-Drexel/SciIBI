#!/usr/bin/env python3
import re
import sys
import pandas as pd
from pathlib import Path

BASE_DIR = Path("/home/hf385/qwenomni/data/coding_step1")

if len(sys.argv) < 2:
    print("Usage: python add_groundtruth.py <file_stem>")
    print("Example: python add_groundtruth.py dataset_big_discourse_20250812")
    sys.exit(1)

file_stem = sys.argv[1].strip()
csv_path = BASE_DIR / f"{file_stem}.csv"
df = pd.read_csv(csv_path, dtype=str).fillna("")

# ---------- helpers ----------
def norm(s: str) -> str:
    x = str(s).strip().lower()
    x = x.replace("，", ",").replace("–", "-").replace("—", "-")
    x = re.sub(r"\s+", " ", x)
    return x

def parse_numeric_label(label: str):
    """
    Strictly parse only when label is in numeric format:
      '2'
      '2-3'
      '2, 2-3'
      '2, I'
      '2, 2-3, I'
    Returns {'p': int|None, 's': int|None, 'e': 'P/A/C/I'|None}
    Returns None if not in numeric format (e.g., 'discourse 1')
    """
    t = norm(label)
    # Normalize comma spacing and split
    t = re.sub(r"\s*,\s*", ",", t)
    parts = [p for p in t.split(",") if p]  # e.g. ['2','2-3','i']
    if not parts:
        return None

    def is_p(x):   return re.fullmatch(r"[1-8]", x) is not None
    def is_ps(x):  return re.fullmatch(r"[1-8]-[1-4]", x) is not None
    def is_e(x):   return re.fullmatch(r"[paci]", x) is not None

    # Single segment
    if len(parts) == 1:
        x = parts[0]
        if is_p(x):
            return {"p": int(x), "s": None, "e": None}
        if is_ps(x):
            p,s = x.split("-")
            return {"p": int(p), "s": int(s), "e": None}
        if is_e(x):
            return {"p": None, "s": None, "e": x.upper()}
        return None

    # Multiple segments: must start with pure practice number
    if not is_p(parts[0]):
        return None

    p = int(parts[0]); s = None; e = None
    for tok in parts[1:]:
        if is_ps(tok):
            p2, s2 = tok.split("-")
            if int(p2) != p:  # Prefix mismatch, invalid
                return None
            s = int(s2)
        elif is_e(tok):
            e = tok.upper()
        else:
            return None
    return {"p": p, "s": s, "e": e}

def is_discourse_label(label: str) -> bool:
    t = norm(label)
    return t in {"big idea", "discourse 1", "discourse 2", "discourse 3"}

# ---------- mappings ----------
disc_map = {
    "big idea":   "Big Idea: Selecting big ideas, treating them as models",
    "discourse 1":"Discourse 1: Eliciting students’ ideas, using them to adapt instruction",
    "discourse 2":"Discourse 2: Choosing activity and framing intellectual work",
    "discourse 3":"Discourse 3: Pressing for explanation",
}

practice_map = {
    1: "Practice 1: Asking questions",
    2: "Practice 2: Developing and using models",
    3: "Practice 3: Planning and carrying out investigations",
    4: "Practice 4: Analyzing and interpreting data",
    5: "Practice 5: Using mathematics and computational thinking",
    6: "Practice 6: Constructing explanations",
    7: "Practice 7: Engaging in argument from evidence",
    8: "Practice 8: Obtaining, evaluating, and communicating information",
}
# 2, 3, 4, 6, 7 -> I, C, P, A

subpractice_map = {
    "1-1": "Ask probing questions about the relevant phenomena",
    "1-2": "Ask probing questions to design a study/investigation",
    "1-3": "Ask probing questions as part of scientific inquiry to develop models and explanations",
    "1-4": "Respond to probing questions as part of scientific inquiry to develop models and explanations",
    "2-1": "Develop a model(s) to explain phenomena",
    "2-2": "Evaluate model(s)",
    "2-3": "Revise and elaborate model(s)",
    "2-4": "Apply a model(s) to make prediction(s)",
    "3-1": "Decide what variables to investigate",
    "3-2": "Formulate hypothesis",
    "3-3": "Design investigation procedures",
    "3-4": "Systematically document outcomes of the investigation",
    "4-1": "Decompose observational data into components",
    "4-2": "Identify patterns in the dataset",
    "4-3": "Summarize data in a variety of forms (e.g., table, chart, graph, diagram, and/or figure)",
    "4-4": "Triangulate interpretations across multiple data sources",
    "5-1": "Identify the trends in the data for each variable",
    "5-2": "Use of symbols to represent ideas and/or data",
    "5-3": "Use of computers and/or other technology tools to explore core ideas",
    "5-4": "Use of computers and/or other technology tools to analyze data",
    "6-1": "Generate explanations from observed data",
    "6-2": "Generate explanations from existing/prior knowledge",
    "6-3": "Generate explanations through comparison of alternative explanations",
    "6-4": "Generate explanations using multiple modes (e.g., table, chart, graph, diagram, and/or figure)",
    "7-1": "Construct argument using evidence (data + reasoning) to support a claim",
    "7-2": "Critique claims/media reports using evidence (data + reasoning) to identify possible flaws, weaknesses, and strengths in scientific arguments",
    "7-3": "Connect arguments to disciplinary core ideas of science and crosscutting concepts",
    "7-4": "Consider/address alternative arguments and/or counter arguments",
    "8-1": "Communicate ideas and/or accomplishments through multimodal representation (e.g., words, gestures, diagrams, charts, symbols and mathematics, videos, and/or Internet)",
    "8-2": "Communication involving meaning making acts",
    "8-3": "Communication involving persuasive acts",
    "8-4": "Communication focusing on core ideas of the unit being taught",
}

engagement_map = {
    "P": "Passive — Receiving",
    "A": "Active — Manipulating",
    "C": "Constructive — Self-constructing",
    "I": "Interactive — Dialoguing",
}

# practice × engagement description (description_PE)
pe_map = {
  (1,"P"): "Work individually to receive a complete question to answer or investigate",
  (1,"A"): "Work individually to select one of the questions provided in the learning materials",
  (1,"C"): "Work individually to generate an original question",
  (1,"I"): "Collaborate with a peer or peers to generate an original question",

  (2,"P"): "Work individually to watch and receive a complete model that does not require additional development",
  (2,"A"): "Work individually to select one of the models provided in the learning materials; follow a set procedure to develop a model",
  (2,"C"): "Work individually to develop a model",
  (2,"I"): "Develop a model through peer co-construction to explain a phenomenon",

  (3,"P"): "Work individually to watch and receive complete procedures and plans for investigation",
  (3,"A"): "Work individually to select and follow fixed procedures and plans for investigation",
  (3,"C"): "Work individually to generate procedures and plans for investigation",
  (3,"I"): "Collaborate with peers to generate procedures and plans for investigation",

  (4,"P"): "Work individually to watch and receive a lecture about the patterns in and results of data",
  (4,"A"): "Work individually to follow a fixed procedure to analyze data",
  (4,"C"): "Work individually to analyze and interpret data beyond learning materials provided",
  (4,"I"): "Collaborate with peers to analyze and interpret data beyond learning materials provided",

  (5,"P"): "Work individually to watch and receive a lecture about how to calculate, represent, encode, and symbolize data",
  (5,"A"): "Work individually to follow a fixed procedure to calculate, represent, encode, and symbolize data",
  (5,"C"): "Work individually to calculate, represent, encode, and symbolize data in a way beyond what learning materials provide",
  (5,"I"): "Collaborate with peers to calculate, represent, encode, and symbolize data in a way beyond what learning materials provide",

  (6,"P"): "Work individually to receive explanations from learning materials",
  (6,"A"): "Work individually to explain data or phenomena by following fixed instruction",
  (6,"C"): "Work individually to construct explanation of data or phenomena",
  (6,"I"): "Collaborate with peers to construct an explanation of data or phenomena",

  (7,"P"): "Work individually to receive a constructed argument using provided evidence",
  (7,"A"): "Work individually to construct an argument using evidence by following fixed instruction",
  (7,"C"): "Work individually to construct an argument by interpreting data as evidence",
  (7,"I"): "Collaborate with peers to construct argument by interpreting data as evidence",

  (8,"P"): "Work individually to receive information or conclusion without discussion, debate, or debunking",
  (8,"A"): "Work individually to follow a fixed procedure and format to present ideas",
  (8,"C"): "Work individually to express and evaluate one's own ideas (e.g., individual writing activities)",
  (8,"I"): "Collaborate with peers to comprehend, critique, and construct ideas",
}

# ---------- groundtruth columns (safe) ----------
df["groundtruth_discourse"] = df["label"].apply(lambda x: disc_map.get(norm(x), ""))

def gt_practice_from_label(x):
    comp = parse_numeric_label(x)
    return practice_map.get(comp["p"], "") if comp and comp["p"] else ""

def gt_subpractice_from_label(x):
    comp = parse_numeric_label(x)
    if comp and comp["p"] and comp["s"]:
        return subpractice_map.get(f"{comp['p']}-{comp['s']}", "")
    return ""

def gt_engagement_from_label(x):
    comp = parse_numeric_label(x)
    return engagement_map.get(comp["e"], "") if comp and comp["e"] else ""

df["groundtruth_practice"]    = df["label"].apply(gt_practice_from_label)
df["groundtruth_subpractice"] = df["label"].apply(gt_subpractice_from_label)
df["groundtruth_engagement"]  = df["label"].apply(gt_engagement_from_label)

# ---------- code-only columns (safe) ----------
def practice_code(x):
    comp = parse_numeric_label(x); return str(comp["p"]) if comp and comp["p"] else ""

def subpractice_code(x):
    comp = parse_numeric_label(x); return str(comp["s"]) if comp and comp["s"] else ""

def engagement_code(x):
    comp = parse_numeric_label(x); return comp["e"] if comp and comp["e"] else ""

df["practice"]    = df["label"].apply(practice_code)
df["subpractice"] = df["label"].apply(subpractice_code)
df["engagement"]  = df["label"].apply(engagement_code)

# ---------- practice × engagement text ----------
def pe_text(row):
    try:
        p = int(row["practice"]) if row["practice"] else None
        e = row["engagement"] if row["engagement"] else None
        return pe_map.get((p, e), "")
    except Exception:
        return ""

df["description_PE"] = df.apply(pe_text, axis=1)

# ---------- save ----------
out_path = BASE_DIR / f"{file_stem}_with_gt.csv"
df.to_csv(out_path, index=False)
stats = {
    "disc": int((df["groundtruth_discourse"] != "").sum()),
    "prac": int((df["groundtruth_practice"] != "").sum()),
    "subp": int((df["groundtruth_subpractice"] != "").sum()),
    "eng": int((df["groundtruth_engagement"] != "").sum()),
    "pe":   int((df["description_PE"] != "").sum()),
}
print(f"✅ Saved to {out_path} | filled -> {stats}")
