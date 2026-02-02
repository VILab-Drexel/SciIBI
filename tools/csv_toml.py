import os, sys, re
from pathlib import Path
import pandas as pd
import toml

# Configurable via environment variables
BASE_DIR = Path(os.environ.get('SCIIBI_DATA_DIR', './video_data/'))

def clip_index(clip_name: str) -> int:
    m = re.search(r'-(\d+)$', str(clip_name).strip())
    return int(m.group(1)) if m else 10**9  # no index -> push to end

def main():
    if len(sys.argv) < 3:
        print("Usage: python csv_to_toml.py <file_stem> <topic>")
        print("Example: python csv_to_toml.py dataset_big_discourse_20250812 nsta")
        sys.exit(1)

    file_stem = sys.argv[1].strip()
    topic     = sys.argv[2].strip()

    csv_path  = BASE_DIR / f"{file_stem}.csv"
    out_toml  = BASE_DIR / f"{file_stem}.toml"
    VIDEO_BASE = Path(os.environ.get('SCIIBI_VIDEO_ROOT', './data/clips')) / topic

    df = pd.read_csv(csv_path, dtype=str).fillna("")
    # strip columns we care about
    for col in ("original_name","clip_name","start_time","end_time"):
        if col not in df.columns:
            raise SystemExit(f"CSV missing required column: {col}")
        df[col] = df[col].map(lambda x: x.strip())

    # drop rows with empty times
    df = df[(df["start_time"] != "") & (df["end_time"] != "")]
    if df.empty:
        raise SystemExit("No valid rows after filtering missing times.")

    videos = []
    # keep CSV order per original_name, but inside a group sort by clip_name numeric suffix
    for original, g in df.groupby("original_name", sort=False):
        g = g.sort_values(key=lambda s: s.map(clip_index), by="clip_name", kind="stable")
        src_mp4 = VIDEO_BASE / f"{original}.mp4"
        clips = [f"{row.start_time}-{row.end_time}" for _, row in g.iterrows()]
        clip_names = [row.clip_name for _, row in g.iterrows()]

        videos.append({
            "original_name": original,
            "filenames": [str(src_mp4)],
            "clip": clips,
            "clip_names": clip_names,
        })

        if not src_mp4.exists():
            print(f"WARNING: source video not found: {src_mp4}")

    out_toml.parent.mkdir(parents=True, exist_ok=True)
    with out_toml.open("w", encoding="utf-8") as f:
        toml.dump({"video": videos}, f)

    print(f"✅ Saved TOML -> {out_toml}")

if __name__ == "__main__":
    main()
