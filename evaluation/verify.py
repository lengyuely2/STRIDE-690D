"""Offline integrity and result checks. Requires only Python 3.9 or later."""
from hashlib import sha256
import json
from pathlib import Path

from score import RECORDED, additional_cans, read_csv, hit, score

ROOT = Path(__file__).resolve().parents[1]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(p):
    with p.open("rb") as f:
        h = sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def validate_models():
    for line in (RECORDED / "assets.sha256").read_text().splitlines():
        expected, name = line.split("  ", 1)
        check(digest(ROOT / name) == expected, f"Asset mismatch: {name}")
    student = digest(ROOT / "models/edgetam_distilled.pt")
    n = 0
    for group, file, key in (
        ("stride-distilled", "stride-model.json", "checkpoint_sha256"),
        ("stride-joint", "stride-joint.json", "source_checkpoint_sha256"),
    ):
        directory = ROOT / "android/models" / group
        meta = json.loads((directory / file).read_text())
        check(meta[key] == student, f"Student mismatch in {file}")
        for name, expected in meta["assets"].items():
            check(digest(directory / name) == expected, f"Mismatch in {group}/{name}")
            n += 1
    check(n == 9, "Expected seven ONNX graphs and two embedding files")
    print("Model, graph, embedding and video checksums passed.\n")


def verify_measurements():
    pc = score(RECORDED / "pc", RECORDED / "pepper_tablet.json", False)
    check(pc == {"template": (5, 3), "pretrained": (5, 0), "distilled": (5, 5),
                 "joint_only": (5, 5), "assign_only": (5, 5), "joint": (5, 0),
                 "tablet": (5, 5)}, "Pepper-can scores changed")
    tablet = json.loads((RECORDED / "pepper_tablet.json").read_text())["events"]
    check((len(tablet), sum(e["visible"] for e in tablet)) == (2683, 2390), "Pepper visibility")
    cans = additional_cans()
    check(cans == {"7L": (5, 0, 5, 0), "7R": (5, 0, 5, 5), "8L": (5, 5, 0, 5),
                   "8R": (5, 0, 0, 0)}, "Additional tablet scores changed")
    print("\nSaved video on Android: frames, fps, sampled peak PSS (MiB)")
    for run in json.loads((RECORDED / "cookies.json").read_text()):
        peak = max(run["pss_kib"]) / 1024
        fps = run["frames"] / run["seconds"]
        check(peak == run["peak_pss_mib"] and abs(fps - run["fps"]) < .001, "Cookie profiling")
        print(f"Cookie {run['target']}: {run['frames']}  {fps:.2f}  {peak:.1f}")
    for run in json.loads((RECORDED / "cans.json").read_text()):
        fps = run["frames"] / run["time_s"]
        check(abs(fps - run["fps"]) < .01, "Additional can timing")
        print(f"Can {run['clip']}{run['side']}: {run['frames']}  {fps:.2f}  {run['peak_pss_mib']:.1f}")
    print("\nSelected desktop controls with a box prompt: hits, fps")
    rows = read_csv(RECORDED / "pc_controls.csv")
    for name in ("5L", "5R", "6L", "6R"):
        group = [r for r in rows if r["clip"] + r["side"] == name]
        count = sum(int(r["area"]) > 0 and hit((float(r["cx"]), float(r["cy"])),
                    tuple(float(r[k]) for k in ("left", "top", "right", "bottom"))) for r in group)
        check(len(group) == count == (21 if name[0] == "5" else 26), f"Control {name}")
        print(f"{name}: {count}/{len(group)}  {int(group[0]['frames']) / float(group[0]['seconds']):.2f}")


if __name__ == "__main__":
    validate_models()
    verify_measurements()
    print("\nAll recorded checks passed.")
