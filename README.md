# STRIDE · Tracking look-alike objects on Android

**University of Massachusetts Amherst · ECE 690D · Group 4**

Prasanna Sridhar, Vijay Rayavarapu and Yan Liu

A user selects an object once. When a second object covers it or crosses its path, can the tracker follow the original selection? STRIDE pairs a distilled EdgeTAM model with an Android tracker that checks both a local landmark and the outline of the whole object.

| Select the left package | Hide the box during overlap | Recover the selected package |
| :---: | :---: | :---: |
| ![Red outline around the left cookie package](docs/cookie-before.jpg) | ![The second package covers the target and the overlay disappears](docs/cookie-overlap.jpg) | ![The red outline returns to the original left package](docs/cookie-after.jpg) |

**Watch the recorded tablet runs** · [Pepper-can swap](android/demo/left-can-tracked.mp4) · [Left cookie](android/demo/cookie-left-tracked.mp4) · [Right cookie](android/demo/cookie-right-tracked.mp4) · [Original pepper video](android/demo/pepper-cans.mp4)

In the pepper video, watch **11–16 seconds**. The can that starts on the left reappears on the right. In the cookie video the packages finish on their original sides, so it illustrates temporary occlusion. If GitHub offers no preview, use **Download raw file**.

## Check the results in under a minute

The main branch contains the Python tracker, both checkpoints, the Android application, the exported graphs, sample videos and evaluation records. A standard Git clone is sufficient. Python 3.9+ can check the included results without a GPU, tablet or Python packages.

```sh
git clone https://github.com/lengyuely2/STRIDE-690D.git
cd STRIDE-690D
python evaluation/verify.py
```

The script checks file hashes, recalculates localization hits from recorded predictions and reference boxes, and checks the timing and memory data. To generate new predictions, follow the [PC replay](#replay-the-pc-experiments) or [Android instructions](#run-on-an-android-tablet).

## How the system works

| Component | What we implemented |
| --- | --- |
| [Teacher and student](make_pseudo_labels.py) | SAM 2.1 Hiera-L tracks each object separately offline. We merge the masks, keep in-view occlusions and use these labels to fine-tune EdgeTAM. Both the published and distilled student weights are in [models](models/). |
| [Desktop tracker](run_tracker.py) | Our optional two-object mode finds a look-alike by multi-scale matching, constrains mask overlap and uses separate Kalman predictions to assign identities. The loader decodes frames on demand and discards stale tracking state. |
| [Tablet tracker](android/src/edu/umass/focuslocal/WholeObjectTracker.java) | A box prompt initializes the student mask. Our code chooses a landmark inside it, associates the target and a competing landmark, and checks the whole shape before drawing. A weak match hides the overlay. GrabCut refines accepted outlines. |
| [Mobile deployment](android/) | We export the student to ONNX and check it against PyTorch. Java runs inference and tracking locally. Camera2 supplies live frames, and Android media APIs decode and export saved video. |

The tablet demo uses **Whole object** mode. It runs the student and the Android matching logic. The teacher stays offline, and the desktop joint tracker is a separate experiment. See [training, model export and code provenance](docs/method.md).

## What we measured

### First swap in a held-out pepper-can video

A **hit** means the predicted center falls inside a manually marked box for the original can. Each column covers five visible checkpoints in **one** exchange. A missing prediction counts as a miss. PC timings are from the original RTX 4070 Laptop GPU runs and exclude video export.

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

The replay runs five neural configurations and the grayscale baseline. It writes overlays, per-frame CSVs and timing logs under `results/pepper/`. Use a new output directory for each repeat. For a smaller test run `python evaluation/replay.py --variants distilled --out results/single`. See [how to use another video](evaluation/README.md#track-another-video).

## References and credits

- Chong Zhou et al., [EdgeTAM](https://openaccess.thecvf.com/content/CVPR2025/html/Zhou_EdgeTAM_On-Device_Track_Anything_Model_CVPR_2025_paper.html), CVPR 2025. Student architecture and published baseline.
- Nikhila Ravi et al., [SAM 2](https://proceedings.iclr.cc/paper_files/paper/2025/hash/45c1f6a8cbf2da59ebf2c802b4f742cd-Abstract-Conference.html), ICLR 2025. [SAM 2.1 teacher checkpoints](https://github.com/facebookresearch/sam2#download-checkpoints).
- Cheng-Yen Yang et al., [SAMURAI](https://arxiv.org/abs/2411.11922), 2024. Motion-aware tracking reference.
- Carsten Rother, Vladimir Kolmogorov and Andrew Blake, [GrabCut](https://doi.org/10.1145/1015706.1015720), 2004. Foreground refinement.

This release combines [the team's desktop code and weights](https://github.com/mynamasp/stride/tree/386d45f8662207b99e2c75e2dc7a2b97544486e1) with [the Android contribution](https://github.com/lengyuely2/stride/tree/1e7eef76966de89553c10690ba01002ae012c09b/android). See [third-party notices](android/third_party/). The 21 original training videos and the cluster training launcher are outside this release.
