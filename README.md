# STRIDE · Spatial-aware tracking of identical objects

**University of Massachusetts Amherst · ECE 690D · Group 4**

Prasanna Sridhar, Vijay Rayavarapu and Yan Liu

Click an object on the PC or draw a box around it on an Android tablet. STRIDE follows the selected object when a look-alike crosses its path. The challenge is keeping track of the original object when the two swap places.

| Select the left package | Hide the box during overlap | Recover the selected package |
| :---: | :---: | :---: |
| ![Red outline around the left cookie package](docs/cookie-before.jpg) | ![The second package covers the target and the overlay disappears](docs/cookie-overlap.jpg) | ![The red outline returns to the original left package](docs/cookie-after.jpg) |

**Watch the recorded tablet runs** · [Pepper-can swap](android/demo/left-can-tracked.mp4) · [Left cookie](android/demo/cookie-left-tracked.mp4) · [Right cookie](android/demo/cookie-right-tracked.mp4) · [Original pepper video](android/demo/pepper-cans.mp4)

In the pepper video, watch **11–16 seconds**. The can that starts on the left reappears on the right. In the cookie video the packages finish on their original sides, so it illustrates temporary occlusion. If GitHub offers no preview, use **Download raw file**.

## Check the results in under a minute

Use Python 3.9+ to check the recorded results. This step needs no GPU, tablet or third-party packages.

```sh
git clone https://github.com/lengyuely2/STRIDE-690D.git
cd STRIDE-690D
python evaluation/verify.py
```

The script checks file hashes, recalculates localization hits from recorded predictions and reference boxes, and checks the timing and memory data. To generate new predictions, follow the [PC replay](#replay-the-pc-experiments) or [Android instructions](#run-on-an-android-tablet).

## How the system works

**Joint tracking** gives each object a Kalman filter. The PC tracker uses their predicted motion to decide which mask belongs to the selected target.

**Mask distillation** uses SAM 2.1 Hiera-L offline to generate training masks for EdgeTAM. Of **21 recordings** (19 identical pairs and 2 controls), we used 17 for training and 4 for validation. The pepper-can test video was separate.

| Stage | Code and purpose |
| --- | --- |
| Prepare video and labels | [extract_frames.py](extract_frames.py) samples video frames. [make_pseudo_labels.py](make_pseudo_labels.py) tracks each identity separately with the teacher and merges the masks. [check_labels.py](check_labels.py) flags suspect labels for review. |
| Select weights | [edgetam.pt](models/edgetam.pt) contains the published weights. [edgetam_distilled.pt](models/edgetam_distilled.pt) contains our fine-tuned weights. Both use the [same architecture](models/edgetam.yaml). |
| Track on PC | [patch_edgetam.py](patch_edgetam.py) fixes a tensor reshape for multi-object batches. [run_tracker.py](run_tracker.py) handles prompts, prunes old memory and optionally tracks the look-alike. |
| Evaluate | [flag_swaps.py](flag_swaps.py) flags possible identity changes. [compare_variants.py](compare_variants.py) compares run summaries. [score.py](evaluation/score.py) checks predictions against manually marked boxes. |
| Deploy on Android | [Export scripts](android/export/) convert the student to ONNX. [WholeObjectTracker.java](android/src/edu/umass/focuslocal/WholeObjectTracker.java) checks a local landmark and the full outline, hides uncertain matches and uses GrabCut to refine accepted outlines. |

**Android deployment** combines the distilled student with local appearance matching in **Whole object** mode. The desktop Kalman tracker runs separately. See [training and deployment details](docs/method.md).

## What we measured

### Early desktop experiments

After occlusion, pretrained EdgeTAM followed the can at the original location, even with motion-guided mask selection and box prompts. SAM 2.1 Hiera-L followed the selected can through the swap. That observation led us to use it as the teacher.

| Early PC experiment | Main finding |
| --- | --- |
| Full pepper-can video · 1,342 frames sampled at 15 Hz | Pretrained EdgeTAM produced an empty mask or a negative object score on **8.3% of frames**. The script flagged **8 possible swaps** for visual review. |
| Joint tracking · 4 synthetic crossings on CPU | The tracker ended on the correct target in **3 of 4** scenarios. It followed the wrong object when the target passed behind its twin. |
| Memory on a real clip · one vs. two objects | Tracking the look-alike increased total memory from **219 to 230 MB** (about 5%). Tracking state grew from 6.1 to 17.1 MB. |

### First swap in a held-out pepper-can video

We then examined the **first 20 seconds** of the same clip (301 PC frames). We scored five visible checkpoints before and five after one exchange. A hit means the predicted center fell inside the manually marked target box. Missing predictions count as misses. RTX 4070 Laptop GPU timings exclude video export.

| Method | Before swap | After swap | PC ms/frame |
| --- | ---: | ---: | ---: |
| Fixed grayscale template · simple baseline | 5/5 | 3/5 | — |
| Published EdgeTAM · literature baseline | 5/5 | 0/5 | 56.6 |
| Distilled EdgeTAM · one target | 5/5 | 5/5 | 57.4 |
| Distilled EdgeTAM · two objects | 5/5 | 5/5 | 70.1 |
| Two objects + motion assignment | 5/5 | 5/5 | 73.0 |
| Assignment + correction and reacquisition | 5/5 | 0/5 | 76.3 |
| Android whole-object tracker | 5/5 | 5/5 | — |

**Ablations.** Holding the single-target setup fixed, switching to distilled weights recovered the selected can at all five post-swap checks. Holding the two-object setup fixed, motion assignment added 2.9 ms/frame with no additional hits. Enabling correction and reacquisition together lost the target on this exchange. Their individual effects remain unresolved. The tablet used a box and a different sampling rate, so its row compares complete systems.

### Saved-video measurements on the tablet

**Xiaomi Pad 6** · Snapdragon 870 · 8 GB RAM · Android 14 · ONNX Runtime 1.23.2 · FP32 CPU inference

| Selection | Frames | Box visible | Processing time | Frames/s | Peak PSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Left cookie | 808 | 72.0% | 89.0 s | 9.08 | 437.0 |
| Right cookie | 808 | 65.5% | 88.3 s | 9.15 | 418.8 |

The tablet took about 89 seconds to process and export the 27-second clip. PSS is the app's proportional share of RAM. Box visibility measures how often an overlay appeared. It cannot establish identity accuracy. Sustained live-camera speed remains unmeasured.

**Where tracking fails.** In two more can recordings, changing the initial selection changed the outcome. The right can in clip 7 and left can in clip 8 scored 5/5 at the end. The opposite selections scored 0/5. See the [full protocol, all four runs and PC controls](evaluation/README.md).

## Run on an Android tablet

Use an ARM64 device with Android 8.0 or later. Install Python 3.9+, JDK 17 and Android SDK packages `platforms;android-28`, `build-tools;28.0.3` and `platform-tools`. Set `ANDROID_HOME`, add platform-tools to your PATH, enable USB debugging and connect the device.

```sh
python android/build.py
adb devices
adb install -r android/build/Focus-Local.apk
```

The build downloads and verifies the Android dependencies and packages the included ONNX files. No desktop model server is required.

1. Open **Focus Local**. The app opens the controls in the tablet browser at `http://localhost:8765/`.
2. Choose **Test video → Use pepper-can example** and keep **Whole object** selected.
3. Draw a tight rectangle around the entire left can. Tap **Find objects in selection**, confirm the mask and tap **Start tracking**.
4. Choose **Download processed video** after export. For a live target, choose **Camera → Freeze & select target** before drawing.

See the [Android guide](android/README.md) for selection coordinates, Windows/WSL builds, camera use and troubleshooting.

## Replay the PC experiments

Use Linux or WSL with Python 3.11. The recorded runs used PyTorch 2.5.1, torchvision 0.20.1 and CUDA 12.1. Run the following commands from this repository's root. The external EdgeTAM checkout supplies the `sam2` package.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
git clone https://github.com/facebookresearch/EdgeTAM.git EdgeTAM
git -C EdgeTAM checkout 7711e012a30a2402c4eaab637bdb00a521302c91
SAM2_BUILD_CUDA=0 python -m pip install --no-build-isolation -e ./EdgeTAM
python patch_edgetam.py
python evaluation/replay.py
```

The replay runs five neural configurations and the grayscale baseline. It writes overlays, per-frame CSVs and timing logs under `results/pepper/`. Use a new output directory for each repeat. See [how to use another video](evaluation/README.md#track-another-video).

<details>
<summary>Run the PC tracker directly with one or two objects</summary>

After setup, the commands below select the left can at pixel `(384, 350)` in the first extracted 1280 × 720 frame. For your own video, replace these values with the target's horizontal and vertical coordinates. Use an empty frame folder.

```sh
python extract_frames.py android/demo/pepper-cans.mp4 frames/clip 301 2
python run_tracker.py frames/clip 384 350 results/single.mp4 --ckpt models/edgetam_distilled.pt
python run_tracker.py frames/clip 384 350 results/joint.mp4 --ckpt models/edgetam_distilled.pt --auto-distractor --show-distractor
```

The first run tracks only the target. The second finds a look-alike automatically and shows it in blue alongside the red target. For the published baseline, change the single-target checkpoint to `models/edgetam.pt`.

</details>

## References and credits

Prasanna Sridhar's *STRIDE Research Writeup* (November 29, 2026, sections 3, 6 and 7) reports the early PC results and dataset split. The [evaluation records](evaluation/README.md) cover the later checkpoint comparisons and Android measurements.

- Chong Zhou et al., [EdgeTAM](https://openaccess.thecvf.com/content/CVPR2025/html/Zhou_EdgeTAM_On-Device_Track_Anything_Model_CVPR_2025_paper.html), CVPR 2025. Student architecture and published baseline.
- Nikhila Ravi et al., [SAM 2](https://proceedings.iclr.cc/paper_files/paper/2025/hash/45c1f6a8cbf2da59ebf2c802b4f742cd-Abstract-Conference.html), ICLR 2025. [SAM 2.1 teacher checkpoints](https://github.com/facebookresearch/sam2#download-checkpoints).
- Cheng-Yen Yang et al., [SAMURAI](https://arxiv.org/abs/2411.11922), 2024. Motion-aware tracking reference.
- Carsten Rother, Vladimir Kolmogorov and Andrew Blake, [GrabCut](https://doi.org/10.1145/1015706.1015720), 2004. Foreground refinement.

This release combines [the team's desktop code and weights](https://github.com/mynamasp/stride/tree/386d45f8662207b99e2c75e2dc7a2b97544486e1) with [the Android contribution](https://github.com/lengyuely2/stride/tree/1e7eef76966de89553c10690ba01002ae012c09b/android). See [third-party notices](android/third_party/). The original training and validation footage and the cluster training launcher are outside this release.
