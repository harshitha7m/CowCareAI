"""Fine-tune YOLO11n (COCO-pretrained) as a single-class cow detector on CBVD-5 TRAIN videos.

Why: COCO-pretrained detectors reach only AP50 ~0.22 / recall ~0.12 on the held-out CBVD
keyframes (fisheye barn cameras) - see outputs/reports/detector_eval_test.json.

Leakage control: images come only from TRAIN videos (val videos for early stopping); TEST
videos are evaluated afterwards by eval_detector.py and never seen during training.
Speed: neighbouring keyframes of a 10 s clip are near-duplicates, so only FRAMES_PER_VIDEO
keyframes per video are used; backbone frozen; RAM cache; small image size.

Dataset: data/yolo_cbvd/{images,labels}/{train,val}. Images are hard links to the original
JPEGs (same drive, no copy, originals untouched); label .txt files are written only here.

Usage: python -m backend.training.train_detector [--epochs 15] [--imgsz 512] [--pilot]
"""
import argparse
import json
import os
import shutil
import time
from datetime import datetime

import pandas as pd

from backend import config

DS = config.DATA_DIR / "yolo_cbvd"
OUT = config.MODELS_DIR / "detector"
W, H = 1920, 1080


def build_dataset(frames_per_video):
    df = pd.read_csv(config.MANIFEST_DIR / "cbvd_boxes.csv")
    df = df[df.valid_box & df.image_exists & df.split.isin(["train", "val"])]
    keep_ts = {1: [4], 2: [3, 6], 3: [2, 4, 6]}.get(frames_per_video, [2, 3, 4, 5, 6, 7])
    df = df[df.ts.isin(keep_ts)]
    counts = {}
    for split, g in df.groupby("split"):
        (DS / "images" / split).mkdir(parents=True, exist_ok=True)
        (DS / "labels" / split).mkdir(parents=True, exist_ok=True)
        for img, b in g.groupby("image"):
            name = os.path.basename(img)
            dst = DS / "images" / split / name
            if not dst.exists():
                try:
                    os.link(img, dst)
                except OSError:
                    shutil.copyfile(img, dst)  # different drive: fall back to a copy
            cx = ((b.px1 + b.px2) / 2 / W).clip(0, 1)
            cy = ((b.py1 + b.py2) / 2 / H).clip(0, 1)
            bw = ((b.px2 - b.px1) / W).clip(0, 1)
            bh = ((b.py2 - b.py1) / H).clip(0, 1)
            lines = [f"0 {a:.6f} {c:.6f} {d:.6f} {e:.6f}" for a, c, d, e in zip(cx, cy, bw, bh)]
            (DS / "labels" / split / name.replace(".jpg", ".txt")).write_text("\n".join(lines) + "\n")
        counts[split] = dict(images=int(g.image.nunique()), boxes=len(g), videos=int(g.vid.nunique()))
    yaml = DS / "data.yaml"
    yaml.write_text(f"path: {DS.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: cow\n")
    return yaml, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--frames-per-video", type=int, default=2)
    ap.add_argument("--freeze", type=int, default=10)
    ap.add_argument("--pilot", action="store_true", help="1 epoch on 25%% of the data to measure speed")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init", default=str(config.PRETRAINED_DIR / "yolo11n.pt"),
                    help="starting weights (COCO yolo11n, or a stage-1 checkpoint trained on TRAIN videos only)")
    a = ap.parse_args()
    from ultralytics import YOLO

    yaml, counts = build_dataset(a.frames_per_video)
    print("dataset", counts, flush=True)
    name = "pilot" if a.pilot else "cow_yolo11n_cbvd"
    run_dir = OUT / "runs" / name
    t0 = time.time()
    if a.resume and (run_dir / "weights" / "last.pt").exists():
        model = YOLO(str(run_dir / "weights" / "last.pt"))
        model.train(resume=True)
    else:
        model = YOLO(a.init)
        model.train(data=str(yaml), epochs=1 if a.pilot else a.epochs, imgsz=a.imgsz, batch=a.batch,
                    device="cpu", workers=2, cache="ram", single_cls=True, freeze=a.freeze, patience=5,
                    close_mosaic=3, amp=False, plots=False, project=str(OUT / "runs"), name=name, exist_ok=True,
                    fraction=0.25 if a.pilot else 1.0, seed=config.SEED, deterministic=False, verbose=False)
    el = time.time() - t0
    best = run_dir / "weights" / "best.pt"
    meta = dict(version=datetime.now().strftime("%Y%m%d-%H%M%S"), base="yolo11n.pt (COCO)", init=a.init, epochs=a.epochs,
                imgsz=a.imgsz, freeze=a.freeze, frames_per_video=a.frames_per_video, dataset=counts,
                train_seconds=round(el, 1), split="CBVD-5 train videos (val videos for early stopping); test unseen")
    print(json.dumps(meta, indent=2))
    if not a.pilot and best.exists():
        shutil.copyfile(best, OUT / "cow_yolo11n_cbvd.pt")
        (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
        print("saved", OUT / "cow_yolo11n_cbvd.pt")


if __name__ == "__main__":
    main()
