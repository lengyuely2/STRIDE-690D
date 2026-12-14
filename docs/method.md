# Training and deployment

[Project overview](../README.md) · [Measurements](../evaluation/README.md) · [Android build](../android/README.md)

## What connects the two implementations

The common artifact is [the distilled student checkpoint](../models/edgetam_distilled.pt). A desktop process reads the PyTorch weights directly. Android loads FP32 ONNX exports from the same checkpoint. Its SHA-256 is `50a3a4fbfcc7d024e4ccb7ae7889b6d5378a37d8060d98e1cac0f3360bb81901`.

### 1. Generate training masks

The team recorded 21 clips, including 19 pairs of identical objects and two controls. We reserved every fifth clip for validation (17 training and 4 validation). The pepper-can evaluation video was held out. Frame-zero prompts were checked visually.

[make_pseudo_labels.py](../make_pseudo_labels.py) runs SAM 2.1 Hiera-L separately for each identity. Overlapping pixels go to the selected target. An object temporarily hidden inside the scene retains its identity in the sequence. A long disappearance at the image border can end the clip because the identity of a returning object is uncertain. [check_labels.py](../check_labels.py) flags suspicious areas and missing masks for visual review. A plausible mask can still be assigned to the wrong object.

To prepare labels on your own footage, first complete the [desktop setup](../README.md#replay-the-pc-experiments). Place the [official SAM 2.1 Hiera-L checkpoint](https://github.com/facebookresearch/sam2#download-checkpoints) at `EdgeTAM/checkpoints/sam2.1_hiera_large.pt`. Use a unique clip name and an empty frame folder. The following example uses a separate training recording.

```sh
python extract_frames.py training.mp4 data/frames/example 2000 2
# Replace the two example clicks with x, y pixels from your own extracted first frame.
printf 'example 300 350 850 350\n' > clips.txt
python make_pseudo_labels.py clips.txt --teacher sam2.1_large
python check_labels.py data/distill
```

Each line in `clips.txt` holds the clip name and two pairs of coordinates. Omit the second pair for automatic distractor search or use `-` for a single object. The script builds a DAVIS-style directory with JPEG links, indexed masks, previews and split lists. The example demonstrates label generation on one clip. Use independent clips for validation.

### 2. Distill the student

We initialized EdgeTAM from its [published weights](../models/edgetam.pt) and trained it on the teacher masks using the SAM 2 training objective. The project used the [SAM 2 training framework](https://github.com/facebookresearch/sam2/tree/main/training) with a MOSE-based configuration and [EdgeTAM model settings](../models/edgetam.yaml).

| Setting | Project value |
| --- | --- |
| GPU | One NVIDIA A100 on UMass Unity |
| Training resolution | 1024 × 1024 |
| Sequence | 8 frames, stride 2, at most 2 objects |
| Batch size | 1 |
| Learning rates | 5 × 10⁻⁶ overall, 1 × 10⁻⁶ for the image encoder |
| Schedule | 10 epochs, dataset repeat factor 20 |

[export_weights.py](../export_weights.py) strips optimizer state from a training checkpoint. It expects the original weights in `EdgeTAM/checkpoints/` and the training checkpoint under `distill_logs/edgetam_mask_kd/checkpoints/`. Run it only in a separate training checkout because it replaces files in `models/`. The project release provides the trained weights, the preparation code and the training settings. It omits the private recordings, exact cluster configuration and scheduler scripts, so it supports inference and evaluation without promising a full training rerun.

### 3. Track on the desktop

[run_tracker.py](../run_tracker.py) supports single-target propagation, optional motion-aware mask selection, and joint tracking. In joint mode the tracker estimates a whole-object mask, searches for a second object using normalized cross-correlation at five scales (0.8, 0.9, 1.0, 1.1 and 1.25), and rejects overlap with the target. The initial match threshold is 0.5. If automatic search fails, the desktop command stops and asks for a manual distractor click. Supply `--distractor DX DY` instead of `--auto-distractor`, or omit both flags to run a single target.

With two objects, the tracker enforces non-overlap during mask output and memory encoding. It can use a Kalman prediction for each identity, apply corrective prompts and search again with a stricter 0.6 threshold. [The controlled runs](../evaluation/README.md) separate these choices. Frame decoding is lazy, the tracker prunes old state, and it compresses stored masks for later rendering. [patch_edgetam.py](../patch_edgetam.py) handles expanded tensors in the multi-object perceiver by replacing incompatible views with reshapes.

### 4. Export and track on Android

The [export scripts](../android/export/) partition the student into mobile graphs. The [single-object manifest](../android/models/stride-distilled/stride-model.json) records graph checksums and numerical checks on fixed example inputs. The [joint manifest](../android/models/stride-joint/stride-joint.json) covers the additional heads and memory graph. The included manifests describe the original export. Re-exporting can change graph bytes even when numerical outputs agree.

- [WholeObjectTracker](../android/src/edu/umass/focuslocal/WholeObjectTracker.java) chooses a color or texture landmark inside the initial mask. [FollowLabel](../android/src/edu/umass/focuslocal/FollowLabel.java) scores candidates at several scales and maintains a second internal track for a look-alike.
- [FollowWhole](../android/src/edu/umass/focuslocal/FollowWhole.java) fits the original silhouette near the landmark, checks the competing location and suppresses uncertain overlays. It uses one GrabCut iteration to refine the boundary.
- On saved video, the app checks model memory at intervals of at least three seconds of source time. A memory update requires agreement with the visible object and exclusion of the competitor. For live input, the tracker consults this path when appearance tracking loses the target.
- [NativeSession](../android/src/edu/umass/focuslocal/NativeSession.java) coordinates inputs and outputs. [JointTracker](../android/src/edu/umass/focuslocal/JointTracker.java) provides a separate experimental mode. The measurements here use **Whole object**.

## Provenance

The team developed the data preparation, tracking decisions, deployment and evaluation code. Meta supplies the EdgeTAM and SAM 2 architectures. PyTorch and ONNX Runtime execute models, OpenCV provides image operations, and Android handles media and camera access. The project uses [the original PC release](https://github.com/mynamasp/stride/tree/386d45f8662207b99e2c75e2dc7a2b97544486e1) and [the Android branch](https://github.com/lengyuely2/stride/tree/1e7eef76966de89553c10690ba01002ae012c09b/android). The integrated version uses the included checkpoint paths, protects nonempty extraction folders and adds the evaluation scripts. Existing third-party notices remain in [android/third_party](../android/third_party/).
