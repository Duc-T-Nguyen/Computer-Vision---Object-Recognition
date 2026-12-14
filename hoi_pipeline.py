"""
hoi_pipeline.py
===============
Live webcam & training pipeline for the unified OnePassHOINet model
(frozen YOLO perception + lightweight Temporal 1D-TCN HOIHead).

Usage
-----
  # Train the temporal HOI head with clip-level validation:
  python hoi_pipeline.py --train --data data/ --epochs 40

  # Inference with a trained checkpoint:
  python hoi_pipeline.py --checkpoint checkpoints/hoi_head.pt

  # Run untrained (random weights — for pipeline testing only):
  python hoi_pipeline.py --no-checkpoint

  # CPU mode (no CUDA/MPS):
  python hoi_pipeline.py --device cpu --checkpoint checkpoints/hoi_head.pt
"""

import argparse
import os
import time
from collections import Counter, deque

import cv2
import torch

from hoi_model import (
    OnePassHOINet,
    draw_results,
    model_summary,
    train_hoi_head,
)

W, H = 640, 480


class FPSCounter:
    def __init__(self, n=30):
        self._t = deque(maxlen=n)

    def tick(self):
        self._t.append(time.monotonic())

    @property
    def fps(self):
        if len(self._t) < 2:
            return 0.0
        return (len(self._t) - 1) / (self._t[-1] - self._t[0])


def train_model(args):
    save_path = args.checkpoint or "checkpoints/hoi_head.pt"
    print("[Train] Building clip-level temporal dataset from:", args.data)
    train_hoi_head(
        data_root=args.data,
        save_path=save_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
    )
    return save_path


def run_live(args):
    device = args.device

    model = OnePassHOINet(device=device).to(device)
    model_summary(model.head)

    if args.checkpoint:
        if os.path.exists(args.checkpoint):
            model.load_head(args.checkpoint)
        else:
            print(f"[Pipeline] WARNING: checkpoint not found ({args.checkpoint}) → random weights")
    model.eval()
    model._ensure_perception()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {args.camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    cap.set(cv2.CAP_PROP_FPS, 30)

    writer = None
    if args.save:
        writer = cv2.VideoWriter(
            args.save, cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H)
        )

    fps = FPSCounter()
    events = []
    fidx = 0

    print("[Pipeline] Running — q: quit | s: screenshot | r: reset temporal buffer")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.02)
                continue
            fidx += 1

            if frame.shape[:2] != (H, W):
                frame = cv2.resize(frame, (W, H))

            pred = model.predict(frame)

            fps.tick()
            annotated = draw_results(frame, pred, fps.fps)

            cv2.imshow("HOI — OnePassHOINet", annotated)
            if writer:
                writer.write(annotated)

            if pred.hoi_class != "no_interaction":
                events.append(pred.hoi_class)
                if fidx % 15 == 0:
                    sc = ", ".join(f"{c}:{v:.2f}" for c, v in pred.scores.items())
                    print(f"[{fidx:06d}] {pred.hoi_class:<16} conf={pred.confidence:.2f}  scores={{{sc}}}")

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                model.reset_temporal_state()
                print("[Pipeline] Temporal buffer reset.")
            elif key == ord("s"):
                fn = f"hoi_{fidx:06d}.jpg"
                cv2.imwrite(fn, annotated)
                print(f"[Pipeline] Screenshot → {fn}")

    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()

        print(f"\n[Pipeline] Done. frames={fidx}  events={len(events)}")
        if events:
            print("[Pipeline] Interaction breakdown:")
            for lbl, n in Counter(events).most_common():
                print(f"  {lbl:<20} {n:>5} frames")


def parse_args():
    _best_device = (
        "mps" if torch.backends.mps.is_available() else
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    p = argparse.ArgumentParser(
        description="OnePassHOINet — Unified YOLO Perception + Temporal 1D-TCN HOI"
    )
    p.add_argument("--train", action="store_true",
                   help="Train the temporal HOI head before running inference")
    p.add_argument("--data", default="data/",
                   help="Data directory from data_collector.py")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=16, dest="batch_size")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--checkpoint", default=None,
                   help="Path to .pt checkpoint file")
    p.add_argument("--no-checkpoint", action="store_true",
                   help="Run with random weights (testing only)")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--device", default=_best_device, choices=["cuda", "cpu", "mps"])
    p.add_argument("--save", default=None,
                   help="Save annotated output to .mp4")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.train:
        ckpt_path = train_model(args)
        if not args.checkpoint:
            args.checkpoint = ckpt_path

    if not args.no_checkpoint and args.checkpoint is None:
        print("[Pipeline] No --checkpoint given. "
              "Use --train first, or --no-checkpoint for random weights.")
        print("  Example: python hoi_pipeline.py --train --data data/ --epochs 40")
        print("  Then:    python hoi_pipeline.py --checkpoint checkpoints/hoi_head.pt")
    else:
        run_live(args)
