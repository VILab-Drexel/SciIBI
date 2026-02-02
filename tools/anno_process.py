#!/usr/bin/env python3
import argparse, re
from pathlib import Path
from datetime import datetime
import pandas as pd

#BIG_DISCOURSE_PATTERNS = [r'^\s*big\s+idea', r'^\s*discourse']
BIG_DISCOURSE_PATTERNS = [
    r'^\s*big\s*idea',
    r'^\s*discourse\s*\d*',
]
DEFAULT_INPUT_DIR = "./anno_input/"
DEFAULT_OUT_DIR   = "./anno_output/"
DEFAULT_GLOB_PATTERN = "*.txt"

def smart_split(line: str):
    line = line.replace("\u00A0", " ").rstrip("\n")
    parts = re.split(r"\t+", line)
    if len(parts) < 5:
        parts = re.split(r"[ ]{2,}", line.strip())
    return [p.strip() for p in parts if p.strip() != ""]

def parse_line(parts):
    # Expect: label, start_time, start_sec, end_time, end_sec, duration_time, duration_sec, description...
    if len(parts) < 8:
        return None
    label, start_time, start_sec, end_time, end_sec, dur_time, dur_sec = parts[:7]
    desc = " ".join(parts[7:])  # keep fullwidth colon as-is
    def f2(x):
        try: return float(x)
        except: return None
    return {
        "label": label,
        "start_time": start_time, "start_sec": f2(start_sec),
        "end_time": end_time,     "end_sec":   f2(end_sec),
        "duration_time": dur_time,"duration_sec": f2(dur_sec),
        "description": desc,
    }

# ---- Normalize label (discourse1 -> Discourse 1; bigidea -> Big Idea) ----
def normalize_label(label: str) -> str:
    s = str(label).replace("\u00A0", " ").strip()
    s = re.sub(r"\s+", " ", s)  # Collapse multiple spaces
    # First normalize Big Idea (allow concatenation/multiple spaces)
    s = re.sub(r"(?i)^\s*big\s*idea\b", "Big Idea", s)
    # Then normalize Discourse (allow concatenation/multiple spaces), extract number
    s = re.sub(r"(?i)^\s*discourse\s*([0-9]+)\b", lambda m: f"Discourse {int(m.group(1))}", s)
    return s
# ------------------------------------------------------------------------

def is_big_discourse(label: str) -> bool:
    s = label.strip().lower()
    return any(re.search(p, s, flags=re.IGNORECASE) for p in BIG_DISCOURSE_PATTERNS)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", default=DEFAULT_INPUT_DIR)
    ap.add_argument("--out-dir",   default=DEFAULT_OUT_DIR)
    ap.add_argument("--pattern",   default=DEFAULT_GLOB_PATTERN)
    args = ap.parse_args()

    in_dir  = Path(args.input_dir).expanduser()
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(in_dir.glob(args.pattern))
    if not files:
        raise SystemExit(f"No files matched {args.pattern} in {in_dir}")

    rows = []
    for fp in files:
        original_name = fp.stem  # keep like "...-1"
        line_idx = 0
        with fp.open("r", encoding="utf-8", errors="ignore") as f:
            for raw in f:
                raw = raw.strip()
                if not raw:
                    continue
                parts = smart_split(raw)
                rec = parse_line(parts)
                if not rec:
                    continue

                # Normalize label: discourse1 -> Discourse 1, then proceed with classification
                rec["label"] = normalize_label(rec["label"])

                line_idx += 1
                rec.update({
                    "original_name": original_name,
                    "clip_name": f"{original_name}-{line_idx}",
                })
                rows.append(rec)

    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("No valid rows parsed.")

    df["dataset"] = df["label"].apply(is_big_discourse).map({True:"big_discourse", False:"numeric_codes"})

    cols = [
        "original_name", "clip_name",
        "label",
        "start_time", "start_sec",
        "end_time", "end_sec",
        "duration_time", "duration_sec",
        "description"
    ]
    df = df[cols + ["dataset"]].sort_values(["original_name", "clip_name"])

    stamp = datetime.now().strftime("%Y%m%d")
    out_big = out_dir / f"dataset_big_discourse_{stamp}.csv"
    out_num = out_dir / f"dataset_numeric_codes_{stamp}.csv"

    df[df["dataset"]=="big_discourse"][cols].to_csv(out_big, index=False)
    df[df["dataset"]=="numeric_codes"][cols].to_csv(out_num, index=False)

    print(f"Done.\n  Big/Discourse: {(df['dataset']=='big_discourse').sum()} rows -> {out_big}")
    print(f"  Numeric codes: {(df['dataset']=='numeric_codes').sum()} rows -> {out_num}")

if __name__ == "__main__":
    """df = pd.read_csv("data/coding_step1/dataset_big_discourse_20250812.csv")
    print(df.iloc[0])
    exit()"""
    main()