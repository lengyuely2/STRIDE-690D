"""Count identity hits, using the stored traces or new PC or tablet predictions."""
import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORDED = HERE / "recorded"
VIDEO = HERE.parent / "android/demo/pepper-cans.mp4"


def read_csv(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def hit(center, box):
    x1, y1, x2, y2 = box
    return center is not None and x1 <= center[0] <= x2 and y1 <= center[1] <= y2


def match_template(times):
    import cv2

    video = cv2.VideoCapture(str(VIDEO))
    def gray_at(second):
        video.set(cv2.CAP_PROP_POS_FRAMES, second * 30)
        ok, frame = video.read()
        if not ok:
            raise ValueError(f"Cannot decode {VIDEO} at {second}s")
        return cv2.cvtColor(cv2.resize(frame, (400, 225)), cv2.COLOR_BGR2GRAY)

    try:
        patch = gray_at(0)[56:164, 79:166].copy()
        centers = {}
        for second in times:
            scores = cv2.matchTemplate(gray_at(second), patch, cv2.TM_CCOEFF_NORMED)
            x, y = cv2.minMaxLoc(scores)[3]
            centers[second] = (x + patch.shape[1] / 2, y + patch.shape[0] / 2)
        return centers
    finally:
        video.release()


def mobile(events, second):
    event = min(events, key=lambda e: abs(e["sourceSeconds"] - second))
    if abs(event["sourceSeconds"] - second) >= .02:
        raise ValueError(f"No tablet sample within 20 ms of {second}s")
    if not event.get("visible", True) or "box" not in event:
        return None
    x, y, right, bottom = event["box"]
    return (200 * (x + right), 112.5 * (y + bottom))


def score(pc, tablet, template):
    boxes = {int(r["second"]): tuple(int(r[k]) for k in ("left", "top", "right", "bottom"))
             for r in read_csv(RECORDED / "pepper_boxes.csv")}
    if sorted(boxes) != [2, 4, 6, 8, 10, 16, 17, 18, 19, 20]:
        raise ValueError("Invalid set of checkpoints.")
    if template:
        baseline = match_template(boxes)
    else:
        baseline = {int(r["second"]): (float(r["x"]), float(r["y"]))
                    for r in read_csv(RECORDED / "template.csv")}
    centers = {"template": baseline}
    timings = {}
    if pc:
        for item in read_csv(pc / "timings.csv"):
            name = item["variant"]
            timings[name] = float(item["ms_per_frame"])
            rows = {int(r["frame"]): r for r in read_csv(pc / (name + ".csv"))}
            if sorted(rows) != list(range(301)):
                raise ValueError(f"Expected 301 consecutive frame numbers for {name}")
            centers[name] = {}
            for t in boxes:
                row = rows[t * 15]
                centers[name][t] = (float(row["cx"]) * 400 / 1280, float(row["cy"]) * 225 / 720
                                    ) if int(row["area"]) else None
    if tablet:
        events = json.loads(tablet.read_text(encoding="utf-8"))["events"]
        centers["tablet"] = {t: mobile(events, t) for t in boxes}

    results = {}
    print(f"{'Method':16} Before    After    PC ms/frame")
    for name, points in centers.items():
        before, after = [sum(hit(points[t], boxes[t]) for t in times)
                         for times in (sorted(boxes)[:5], sorted(boxes)[5:])]
        results[name] = (before, after)
        print(f"{name:16} {before}/5       {after}/5      {timings.get(name, '-')}")
    return results


def additional_cans():
    results = {}
    for run in json.loads((RECORDED / "cans.json").read_text(encoding="utf-8")):
        totals = {}
        for sample in run["checks"]:
            phase = sample["phase"].split()[0]
            totals.setdefault(phase, []).append(hit(sample["center"], sample["target"]))
        phases = ("Before", "Separated", "Hand", "End")
        if any(len(totals[p]) != 5 for p in phases):
            raise ValueError("Expected five observations per phase.")
        results[str(run["clip"]) + run["side"]] = tuple(sum(totals[p]) for p in phases)
    print("\nAdditional tablet clips: before, separated, hand, end (hits out of 5)")
    for name, counts in results.items():
        print(name, *counts)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pc-dir", type=Path, help="Folder from replay.py")
    parser.add_argument("--tablet", type=Path, help="Whole-object pepper-can diagnostics JSON")
    parser.add_argument("--template", action="store_true", help="Recompute grayscale template matches with OpenCV")
    options = parser.parse_args()
    if options.pc_dir or options.tablet:
        print("New predictions with the fixed template baseline")
        score(options.pc_dir, options.tablet, options.template)
    else:
        print("Recorded pepper-can runs")
        score(RECORDED / "pc", RECORDED / "pepper_tablet.json", options.template)
        additional_cans()
