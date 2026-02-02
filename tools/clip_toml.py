#!/usr/bin/env python3
import os, sys, toml, subprocess
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import threading

# Configurable via environment variables
BASE_DIR    = Path(os.environ.get('SCIIBI_ANNO_DIR', './anno_output/'))
OUT_ROOT    = Path(os.environ.get('SCIIBI_OUTPUT_DIR', './output/clips_annotated/'))
MAX_WORKERS = int(os.environ.get('SCIIBI_MAX_WORKERS', '32'))

def make_logger(log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    def log(msg: str):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        with lock:
            print(line)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
    return log

def safe_name(name: str) -> str:
    # Keep Unicode; only avoid path separators and NUL
    return name.replace("/", "／").replace("\0", "")

def run_clip_worker(src: str, clip_range: str, out_path: str, idx: int):
    """
    Worker for ProcessPoolExecutor.
    Returns (status_msg, ffmpeg_stdout)
    """
    if "-" not in clip_range:
        return (f"ERROR: invalid range '{clip_range}'", "")
    start, end = [t.strip() for t in clip_range.split("-", 1)]
    if start == "00:00:00" and end == "00:00:00":
        return (f"SKIPPED: empty range {idx}", "")

    cmd = [
        "ffmpeg", "-hide_banner", "-y",
        "-ss", start, "-to", end,
        "-i", src,
        "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
        "-c:a", "copy",
        "-movflags", "+faststart",
        out_path,
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode == 0:
        return (f"SUCCESS: {os.path.basename(out_path)}", proc.stdout)
    else:
        return (f"ERROR (exit {proc.returncode}) for {os.path.basename(out_path)}", proc.stdout)

if __name__ == "__main__":
    # usage
    if len(sys.argv) < 3:
        print("Usage: python clip_toml.py <file_stem> <topic>")
        print("Example: python clip_toml.py dataset_big_discourse_20250812 nsta")
        sys.exit(1)

    file_stem = sys.argv[1].strip()
    topic     = sys.argv[2].strip()

    toml_path = BASE_DIR / f"{file_stem}.toml"
    out_dir   = OUT_ROOT / topic
    log_path  = BASE_DIR / f"anno_clip_from_{file_stem}.log"
    log = make_logger(log_path)

    if not toml_path.exists():
        sys.exit(f"ERROR: TOML not found: {toml_path}")

    with toml_path.open("r", encoding="utf-8") as f:
        data = toml.load(f)

    out_dir.mkdir(parents=True, exist_ok=True)

    futures = []
    total_jobs = 0
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for entry in data.get("video", []):
            files = entry.get("filenames", []) or []
            clips = entry.get("clip", []) or []
            names = entry.get("clip_names", []) or []

            if not files:
                log("ERROR: missing filenames"); continue
            # Pick first .mp4 if present
            src = next((p for p in files if str(p).lower().endswith(".mp4")), files[0])
            if not os.path.isabs(src):
                log(f"ERROR: non-absolute source path: {src}"); continue
            if not os.path.exists(src):
                log(f"ERROR: source not found: {src}"); continue
            if not clips:
                log(f"WARNING: no clips for {src}"); continue

            # Pair clips and names; fall back to numbered names if mismatch
            if names and len(names) == len(clips):
                pairs = list(zip(clips, names))
            else:
                base = os.path.splitext(os.path.basename(src))[0]
                if names:
                    log(f"WARNING: clip_names length {len(names)} != clips {len(clips)}; fallback to {base}-<i>")
                pairs = [(cr, f"{base}-{i+1}") for i, cr in enumerate(clips)]

            for i, (cr, nm) in enumerate(pairs, start=1):
                out_name = safe_name(nm) + ".mp4"
                out_path = str(out_dir / out_name)
                # Log a concise "start" line in parent for visibility
                log(f"START {os.path.basename(src)} seg {i}: {cr} -> {out_name}")
                futures.append(ex.submit(run_clip_worker, src, cr, out_path, i))
                total_jobs += 1

        # Collect results and write full ffmpeg outputs from parent
        for fut in as_completed(futures):
            status, stdout_text = fut.result()
            log(status)
            if stdout_text:
                with open(log_path, "a", encoding="utf-8") as lf:
                    lf.write(stdout_text)

    log(f"✅ All clipping done! Jobs: {total_jobs}, Output dir: {out_dir}")
