# Computer Vision Human-Object Interaction (HOI) Detection

Real-time Human-Object Interaction (HOI) detection for four interaction classes: `throwing`, `catching`, `holding`, and `no_interaction`.

The model (`OnePassHOINet`) combines frozen YOLOv8 pose + object perception (`yolov8n-pose.pt` + `yolov8n.pt`) with a lightweight **27.5K-parameter multi-scale 1D-TCN temporal action head** (`HOIHead`) supporting **Multiple Instance Learning (MIL)** bag pooling during training and rolling 16-frame inference over person-centered, torso-scale-invariant pose, object geometry, and real frame-to-frame kinematics.

---

## Project Structure

- `hoi_model.py` — Unified `OnePassHOINet`, lightweight 1D-TCN `HOIHead`, person-centered invariant feature encoder, clip-level `HOIDataset` with disk caching and augmentations, `HOITrainer`, and `HOIDetector`.
- `test_hoi.py` — Main CLI for training the HOI head and running inference on a live webcam or saved frame folders.
- `hoi_pipeline.py` — Alternate live webcam & training CLI built directly around `OnePassHOINet` (supports resetting the temporal buffer and taking screenshots).
- `data_collector.py` — Webcam tool for recording labeled 3-second training clips (`90` frames @ `30` FPS) organized by HOI class.
- `frames_capture.py` — Utility for capturing unlabeled raw webcam frames into `testing_frames/` for offline evaluation.
- `checkpoints/` — Saved model weights (default: `checkpoints/hoi_head.pt`).
- `data/` — Collected training clips organized by class (`throwing/`, `catching/`, `holding/`, `no_interaction/`), `metadata.json`, and the auto-generated `.hoi_cache/` feature cache.
- `testing_frames/` — Raw captured frame folders (`frame_folder_vid_<N>/`) for offline testing.
- `yolov8n-pose.pt`, `yolov8n.pt` — Pretrained YOLOv8n pose and object detection weights.

---

## Requirements

- **Python** 3.8+ (tested on Python 3.12)
- **Webcam** (for live capture/inference)
- **Packages**:
  - `torch`
  - `ultralytics`
  - `opencv-python`
  - `numpy`

Install all dependencies:

```bash
pip install torch ultralytics opencv-python numpy
```

> **Hardware acceleration:** `test_hoi.py` and `hoi_pipeline.py` automatically select `mps` (Apple Silicon) → `cuda` (NVIDIA GPU) → `cpu`. You can override this at any time with `--device cpu|cuda|mps`.

---

## 1. Capture Training Data

Use `data_collector.py` to record labeled 3-second clips (`90` frames at `30` FPS) from your webcam into `data/<label>/clip_XXXX_frames/`.

### Option A: Auto-record a batch for a specific class

```bash
python3 data_collector.py --label throwing --clips 20
python3 data_collector.py --label catching --clips 20
python3 data_collector.py --label holding --clips 20
python3 data_collector.py --label no_interaction --clips 20
```

### Option B: Interactive label selection

```bash
python3 data_collector.py
```

### Controls & Options
- Press **`SPACE`** to start a 3-second countdown and record the next clip.
- Press **`Q`** to quit the session.
- Optional flags:
  - `--camera <index>` — Webcam index (default: `0`).
  - `--frames-only` — Save only JPEG frames (skip `.mp4` video files).

### Tips for Better Generalization
- Vary your distance from the camera, angle, lighting, and background.
- Record with both left and right hands and multiple COCO-detectable objects (ball, bottle, cup, phone, book, etc.).
- Perform the throw or catch near the middle of the 3-second clip so the full windup/release or approach/grasp is captured.

---

## 2. Train the Model

Train the temporal `HOIHead` on your collected clips in `data/`:

```bash
python3 test_hoi.py --train --data data/ --epochs 40 --batch-size 16
```

*(Equivalent training command via `hoi_pipeline.py`:)*

```bash
python3 hoi_pipeline.py --train --data data/ --epochs 40 --batch-size 16
```

### What happens during training
1. **One-time trajectory & feature caching:** Both `yolov8n-pose.pt` and `yolov8n.pt` extract per-frame keypoints and object bounding boxes for each clip and save raw trajectories plus precomputed `(N_frames, 78)` invariant features into `data/.hoi_cache/*.npz`. Subsequent training runs skip YOLO extraction and run in seconds.
2. **Clip-level train/val split (GroupKFold supported):** Clips are split **80% train / 20% validation** stratified by `clip_id` (frames from the same clip are never split across train and val). `HOIDataset` also supports `k_folds` / `fold_idx` for stratified clip-level cross-validation.
3. **Active-motion trimming, MIL bag pooling & augmentations:** Idle start/end frames of 3-second `throwing`/`catching` clips are trimmed around peak wrist/object motion, and each training sample uses an MIL bag of `3` sub-windows (`(3, 16, 78)`) pooled with attention + max pooling. On-the-fly augmentations include horizontal mirror flips (with left/right keypoint swaps), `0.75×–1.25×` temporal speed jitter, `±10°` rotation / `0.9–1.1×` scale jitter, Gaussian noise, and contiguous `1–4` frame object/wrist dropout.
4. **Regularization, best checkpoint & early stopping:** Uses `Dropout(0.35)`, `AdamW(weight_decay=1e-2)`, `label_smoothing=0.08`, and `CosineAnnealingLR`. Validation loss, accuracy, and **macro-F1** are logged every epoch, and the checkpoint with the highest validation macro-F1 is saved to `checkpoints/hoi_head.pt` (early stopping patience = `12`).

### Useful Training Flags
- `--data <dir>` — Root data directory (default: `data/`).
- `--epochs <N>` — Number of training epochs (default: `30` in `test_hoi.py`, `40` in `hoi_pipeline.py`).
- `--batch-size <N>` — Batch size (default: `8` in `test_hoi.py`, `16` in `hoi_pipeline.py`).
- `--lr <float>` — Learning rate (default: `1e-3`).
- `--checkpoint <path>` — Output `.pt` checkpoint path (default: `checkpoints/hoi_head.pt`).
- `--device <cpu|cuda|mps>` — Device to run extraction and training on.

---

## 3. Run the Model

### Live Webcam Inference (`test_hoi.py`)

```bash
python3 test_hoi.py --live --checkpoint checkpoints/hoi_head.pt
```

- Press **`Q`** to quit.
- Omit `--checkpoint` to test the detector pipeline with untrained weights.
- Add `--debug` to print raw YOLO object detections every 10 frames.
- Add `--save output.mp4` to record the annotated video.

### Live Webcam Inference (`hoi_pipeline.py`)

```bash
python3 hoi_pipeline.py --checkpoint checkpoints/hoi_head.pt
```

- Press **`Q`** to quit, **`S`** to save a screenshot, or **`R`** to reset the 16-frame temporal buffer.
- Use `--no-checkpoint` to test the pipeline without loading weights.
- Use `--camera <index>` or `--save output.mp4` as needed.

### Offline Evaluation on Saved Frame Folders

1. Capture raw frames from your webcam into `testing_frames/frame_folder_vid_<N>/`:

   ```bash
   python3 frames_capture.py
   ```

2. Run inference on the most recent captured folder:

   ```bash
   python3 test_hoi.py --folder --checkpoint checkpoints/hoi_head.pt
   ```

   Or target a specific folder:

   ```bash
   python3 test_hoi.py --folder testing_frames/frame_folder_vid_1 --checkpoint checkpoints/hoi_head.pt
   ```

   - Press **`SPACE`** to pause/resume and **`Q`** to quit.

---

## 4. Upgrading from Older Versions

If you are updating from an earlier version of this repository (the single-frame 2-token Transformer / `CropCNN` / `hoi_epoch030.pt` codebase), follow these steps so everything stays in sync:

1. **Install `ultralytics` if missing:** Earlier READMEs omitted `ultralytics`. Run:
   ```bash
   pip install torch ultralytics opencv-python numpy
   ```
2. **Retrain old checkpoints (breaking architecture change):**
   - Old checkpoints (`checkpoints/hoi_head.pt` from the ~340K-param single-frame Transformer or `checkpoints/hoi_epoch030.pt`) are **not compatible** with the new 27.5K-param temporal 1D-TCN `HOIHead`.
   - Your existing `data/<class>/clip_XXXX_frames/` recordings remain **100% compatible**—no need to re-record.
   - Delete or back up the old checkpoint and retrain:
     ```bash
     rm -f checkpoints/hoi_head.pt checkpoints/hoi_epoch*.pt
     python3 test_hoi.py --train --data data/ --epochs 40 --batch-size 16
     ```
3. **Rebuild the feature cache if you edited or added frames inside an existing clip folder:**
   ```bash
   rm -rf data/.hoi_cache/
   ```
   The next `--train` run will automatically regenerate `data/.hoi_cache/` using both `yolov8n-pose.pt` and `yolov8n.pt`.
4. **Updated script & checkpoint conventions:**
   - `hoi_pipeline.py` is now synced with `hoi_model.py` (`OnePassHOINet` / `HOITrainer`) and defaults to `checkpoints/hoi_head.pt` instead of `checkpoints/hoi_epoch030.pt`.
   - Removed legacy components that caused overfitting or train/test mismatch: synthetic label-leaked velocity (`syn_vel`), unused `CropCNN` image cropping, hardcoded `_geometry_hoi_scores` blending, and `ThrowStateMachine` overrides.
5. **Notes:**
   - `test_hoi.py` uses `HOIDetector` (a wrapper around `OnePassHOINet`) from `hoi_model.py`.
   - `data_collector.py` writes clip metadata to `data/metadata.json`.
   - `frames_capture.py` stores captured frames under `testing_frames/frame_folder_vid_<N>/`.
