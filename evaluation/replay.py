"""Replay the controlled PC runs on the first 20 seconds of the bundled clip."""
import argparse
import csv
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "android/demo/pepper-cans.mp4"
VARIANTS = {
    "pretrained": ("edgetam.pt", []),
    "distilled": ("edgetam_distilled.pt", []),
    "joint_only": ("edgetam_distilled.pt", ["--auto-distractor", "--no-assign"]),
    "assign_only": ("edgetam_distilled.pt", ["--auto-distractor", "--no-correct"]),
    "joint": ("edgetam_distilled.pt", ["--auto-distractor"]),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/pepper",
                        help="New or empty output folder. Existing measurements are never replaced.")
    parser.add_argument("--variants", choices=VARIANTS, nargs="+", default=list(VARIANTS))
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error("Use a new --out directory.")
    out.mkdir(exist_ok=True, parents=True)
    env = dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    with tempfile.TemporaryDirectory(prefix="stride-pepper-") as tmp:
        frames = Path(tmp) / "frames"
        subprocess.run([sys.executable, "extract_frames.py", VIDEO, frames, "301", "2"],
                       cwd=ROOT, env=env, check=True)
        if len(list(frames.glob("*.jpg"))) != 301:
            raise ValueError("Expected 301 frames at 15 Hz, including both endpoints.")
        with (out / "timings.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["variant", "ms_per_frame"])
            for name in dict.fromkeys(args.variants):
                ckpt, flags = VARIANTS[name]
                print(f"Running {name} ...", flush=True)
                cmd = [sys.executable, "-u", "run_tracker.py", frames, "384", "350",
                       out / (name + ".mp4"), "--ckpt", "models/" + ckpt, "--fps", "15", *flags]
                log = out / (name + ".log")
                with log.open("w") as stream:
                    result = subprocess.run(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
                text = log.read_text(errors="replace")
                if result.returncode:
                    print(text[-1500:], file=sys.stderr)
                    result.check_returncode()
                elapsed = re.search(r"tracking speed: .*?\(([0-9.]+) ms/frame\)", text)
                if elapsed is None:
                    raise RuntimeError(f"No timing found in {log}")
                writer.writerow([name, elapsed[1]])
                f.flush()
                print(f"{name}: {elapsed[1]} ms/frame", flush=True)
    subprocess.run([sys.executable, ROOT / "evaluation/score.py", "--pc-dir", out, "--template"],
                   cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
