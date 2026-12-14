# Computer Vision Human-Object Interaction (HOI) Detection

Real-time Human-Object Interaction (HOI) detection for four interaction classes: `throwing`, `catching`, `holding`, and `no_interaction`.

The model (`OnePassHOINet`) combines frozen YOLOv8 pose + object perception (`yolov8n-pose.pt` + `yolov8n.pt`) with a lightweight **27K-parameter multi-scale 1D-TCN temporal action head** (`HOIHead`) operating over a rolling 16-frame window of person-centered, torso-scale-invariant pose, object geometry, and real frame-to-frame kinematics.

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
1. **One-time trajectory caching:** Both `yolov8n-pose.pt` and `yolov8n.pt` extract per-frame keypoints and object bounding boxes for each clip and cache them in `data/.hoi_cache/`. Subsequent training runs skip extraction and run in seconds.
2. **Clip-level train/val split:** Clips are split **80% train / 20% validation** stratified by class (frames from the same clip are never split across train and val).
3. **Motion-aware sampling & augmentation:** Training windows use real frame-to-frame velocities, motion-biased sampling for `throwing`/`catching`, horizontal mirror flips (with left/right keypoint swaps), speed jitter, slight rotation/scale jitter, noise, and random object/wrist dropout.
4. **Best checkpoint & early stopping:** Validation loss, accuracy, and **macro-F1** are logged every epoch. The checkpoint with the highest validation macro-F1 is saved to `checkpoints/hoi_head.pt` (override with `--checkpoint <path>`).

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

- `test_hoi.py` uses `HOIDetector` from `hoi_model.py`.
- `data_collector.py` writes metadata to `data/metadata.json`.
- `frames_capture.py` stores captured frames under `testing_frames/frame_folder_vid_<N>/`.
