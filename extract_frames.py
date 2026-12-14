"""Extract frames from a video for EdgeTAM.

Usage:
    python extract_frames.py <video> <out_dir> [max_frames] [step]

Keeps every <step>-th frame (default 2, i.e. 30 fps -> 15 fps), resizes to 720p height,
and stops after <max_frames> saved frames (default 450, ~30 s at 15 fps).
"""
import os
import sys

import cv2

src, out = sys.argv[1], sys.argv[2]
MAX_FRAMES = int(sys.argv[3]) if len(sys.argv) > 3 else 450
STEP = int(sys.argv[4]) if len(sys.argv) > 4 else 2

if STEP < 1 or MAX_FRAMES < 1:
    sys.exit("step and max_frames must be positive")
if os.path.exists(out) and (not os.path.isdir(out) or os.listdir(out)):
    sys.exit(f"Use a new or empty output folder: {out}")
os.makedirs(out, exist_ok=True)

cap = cv2.VideoCapture(src)
if not cap.isOpened():
    sys.exit(f"Cannot open {src}")

n = 0  # frames read
i = 0  # frames saved
while i < MAX_FRAMES:
    ok, f = cap.read()
    if not ok:
        break
    n += 1
    if (n - 1) % STEP:
        continue
    h, w = f.shape[:2]
    if h > 720:
        f = cv2.resize(f, (int(w * 720 / h), 720))
    if not cv2.imwrite(os.path.join(out, f"{i:05d}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        sys.exit(f"Failed to write frame {i}")
    i += 1
cap.release()

if i == 0:
    sys.exit(f"0 frames saved from {src} - OpenCV could not decode it (install ffmpeg in the env)")
print(f"{i} frames saved to {out} (read {n}, step {STEP}, cap {MAX_FRAMES})")