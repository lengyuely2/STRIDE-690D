# Evaluation and reproducibility

[Project overview](../README.md) · [How the methods connect](../docs/method.md) · [Android guide](../android/README.md)

Run commands from the repository root. The [recorded directory](recorded/) is the immutable input to the offline checks. New runs go into separate folders.

## Recompute the reported scores

```sh
python evaluation/verify.py
python evaluation/score.py
```

Both commands use the Python standard library. [verify.py](verify.py) checks hashes and verifies derived values against the recorded experiments. [score.py](score.py) reads the predictions and checks whether each center is within the reference rectangle, including its boundary. It counts a missing prediction as a miss. With OpenCV installed, `python evaluation/score.py --template` recomputes the simple baseline directly from the video.

### Pepper-can exchange

We marked the original can in a 400 × 225 coordinate system at 2, 4, 6, 8 and 10 seconds before the exchange and 16, 17, 18, 19 and 20 seconds after it. The initial can moves from left to right. The metric measures identity localization at these times. The ten observations are correlated and give no estimate of pixel-level segmentation quality or general success across independent videos.

| Input | How it is used |
| --- | --- |
| [Reference rectangles](recorded/pepper_boxes.csv) | Manual boxes on visible frames, before scoring predictions. |
| [Template centers](recorded/template.csv) | Match the initial grayscale patch using normalized cross-correlation at a fixed scale. |
| [PC predictions and original timings](recorded/pc/) | Each CSV contains 301 frames, sampled at 15 Hz. Convert mask centroids from 1280 × 720 into the reference grid. |
| [Tablet predictions](recorded/pepper_tablet.json) | The closest event within 20 ms supplies a normalized box. Convert its center to the same grid. The full trace contains 2,683 source frames. |

### Controlled PC replay

Use the [PC environment](../README.md#replay-the-pc-experiments) and run `python evaluation/replay.py`. The [runner](replay.py) reads the first 601 frames from the 30 Hz source, keeps every other frame and uses the same initial pixel (384, 350). It writes a video and CSV for each configuration plus logs and `timings.csv`. Use `--out results/second` for a repeat. The optional `--variants` flag accepts one or more row names below.

| Row | Weights | Additional tracking options | Question |
| --- | --- | --- | --- |
| `pretrained` | Published | None | How does the published model handle the exchange? |
| `distilled` | Distilled | None | What changes when only the weights change? |
| `joint_only` | Distilled | `--auto-distractor --no-assign` | How does introducing the second object and joint prompting affect the result? |
| `assign_only` | Distilled | `--auto-distractor --no-correct` | Does motion assignment help with the same two-object setup? |
| `joint` | Distilled | `--auto-distractor` | What happens when correction and reacquisition are enabled together? |

The full joint configuration recorded one identity flip, two corrections and one reacquisition. Its failure cannot be attributed to either correction mechanism in isolation. The [original timings](recorded/pc/timings.csv) and [integration replay](recorded/replay_timings.csv) used an RTX 4070 Laptop GPU. All five sets of 301 CSV predictions matched at the stored precision. The timings vary across runs. The README reports the original values for consistency with the paper. This timing covers the tracking loop and excludes final overlay rendering and encoding.

For a new set of predictions use `python evaluation/score.py --pc-dir results/pepper --template`. The script scores only the selected PC runs and the fixed template unless you also pass a tablet trace.

## Android measurements

Follow [the tablet instructions](../android/README.md) to replay the bundled pepper video in **Whole object** mode. The original selection covered approximately (0.19, 0.25) to (0.42, 0.72) in normalized frame coordinates. The device used a box prompt and processed the saved input at its source frame cadence. This compares complete systems with different inputs and compute budgets.

After tracking finishes, keep the app open. With one authorized device connected, the following commands retrieve the current run from its loopback service. Use an unused local port 8765 and remove only the forwarding rule you created.

```sh
adb forward --no-rebind tcp:8765 tcp:8765
curl -fsS http://127.0.0.1:8765/api/native/diagnostics -o pepper-run.json
adb forward --remove tcp:8765
python evaluation/score.py --tablet pepper-run.json
```

For throughput, time **Start tracking** through completed MP4 export, after target selection. Divide the number of processed source frames by elapsed wall time. For memory, sample `adb shell dumpsys meminfo edu.umass.focuslocal` during processing and divide the largest recorded TOTAL PSS in KiB by 1024. A sampled peak can miss shorter spikes. The cookies were sampled about every two seconds. [Cookie measurements](recorded/cookies.json) include those samples. Box visibility is visible frames divided by all processed frames.

### Selection sensitivity

Each cell counts hits out of five visible checkpoints. **L** or **R** identifies the target's initial side. Clip 7 has the hand event first, while clip 8 has the exchange first. [Full records](recorded/cans.json) include reference boxes on a 320 × 180 grid, predicted centers, outcome labels and gaps.

| Clip and selection | Before | After separation | Hand check | End | Box visible | FPS | Peak PSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7L · tea cans | 5 | 0 | 5 | 0 | 84.8% | 9.95 | 359.4 |
| 7R · tea cans | 5 | 0 | 5 | 5 | 61.8% | 10.31 | 358.3 |
| 8L · juice cans | 5 | 5 | 0 | 5 | 56.3% | 11.03 | 362.3 |
| 8R · juice cans | 5 | 0 | 0 | 0 | 91.6% | 10.53 | 378.3 |

For 7R after separation and 8L at the hand check, all five predictions were hidden. The overlay returned by the last five checks. In 7L and 8R the tracker followed the other can at the end. These paired runs show why visibility alone can be misleading.

### Selected desktop controls

[Clip 5 and 6 records](recorded/pc_controls.csv) are for a separate full-frame box-prompt experiment with published EdgeTAM on the PC. The objects have distinguishable packaging. These examples were selected from six recordings. Both sides scored 21/21 for clip 5 and 26/26 for clip 6, including initialization. Throughput ranged from 27.19 to 27.64 FPS including mask packing and excluding MP4 export. The original private inputs for clips 5–8 are omitted. The included measurements allow re-scoring. The complete pepper input supports an end-to-end rerun.

## Track another video

Use a new output folder. Replace the example click with a point on your target in the extracted first frame.

```sh
python extract_frames.py input.mp4 frames/example 450 2
python run_tracker.py frames/example 384 350 results/custom/example_overlay.mp4 --ckpt models/edgetam_distilled.pt --fps 15
python flag_swaps.py results/custom
```

This example assumes 30 Hz input and keeps every second frame. The extractor resizes frames taller than 720 pixels. Adjust `--fps` for the sampled video. [flag_swaps.py](../flag_swaps.py) identifies suspicious jumps for manual checking. [compare_variants.py](../compare_variants.py) reads per-variant `baseline_summary.csv` files. Review flagged jumps visually before counting identity switches.
