"""Evaluate cow detectors on CBVD-5 keyframes of the held-out TEST videos.

Metrics: AP50 (all-point interpolated), precision/recall at the app's confidence
threshold, mean absolute error of per-image cow counts, CPU latency per image.

Caveats recorded in the report:
  * GT = CBVD behaviour boxes. Partially visible / background cows may be unannotated,
    which counts against precision for every detector equally.
  * The old fine-tuned detector (previous project) was trained on a random per-IMAGE
    split of all CBVD keyframes, so it has seen frames of these test videos: its numbers
    are optimistic and are reported only for reference.

Usage: python -m backend.training.eval_detector [--split test] [--max-images 0]
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

from backend import config

OLD_FINETUNED = Path(r"D:\Desktop\Major_Project0\Projecttttttt\CowCareAI\runs\detect\models\cow_detector\weights\best.pt")
COCO_ANIMALS = [14, 15, 16, 17, 18, 19, 20, 21, 22, 23]


def iou(a, b):
    x1, y1 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x2, y2 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def evaluate(preds, gts, thr_iou=0.5, conf_thr=config.DETECT_CONF):
    recs, n_gt = [], sum(len(g) for g in gts.values())
    count_err, tp_c, fp_c = [], 0, 0
    for img, g in gts.items():
        p = preds.get(img, np.zeros((0, 5)))
        p = p[np.argsort(-p[:, 4])]
        matched = np.zeros(len(g), bool)
        ious = iou(p[:, :4], g) if len(p) and len(g) else np.zeros((len(p), len(g)))
        for i in range(len(p)):
            j = int(np.argmax(ious[i])) if len(g) else -1
            ok = j >= 0 and ious[i, j] >= thr_iou and not matched[j]
            if ok:
                matched[j] = True
            recs.append((p[i, 4], ok))
            if p[i, 4] >= conf_thr:
                tp_c += ok
                fp_c += not ok
        count_err.append(abs(int((p[:, 4] >= conf_thr).sum()) - len(g)))
    recs.sort(key=lambda r: -r[0])
    tp = np.cumsum([r[1] for r in recs])
    fp = np.cumsum([not r[1] for r in recs])
    rec = tp / max(n_gt, 1)
    prec = tp / np.maximum(tp + fp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[1], prec, [0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    ap = float(np.sum((mrec[1:] - mrec[:-1]) * mpre[1:]))
    return dict(AP50=round(ap, 4), precision_at_conf=round(tp_c / max(tp_c + fp_c, 1), 4),
                recall_at_conf=round(tp_c / max(n_gt, 1), 4), count_MAE=round(float(np.mean(count_err)), 3),
                gt_boxes=int(n_gt), images=len(gts), conf_threshold=conf_thr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--only", default="", help="evaluate only candidates whose name contains this; merges into the report")
    args = ap.parse_args()
    df = pd.read_csv(config.MANIFEST_DIR / "cbvd_boxes.csv")
    df = df[(df.split == args.split) & df.valid_box]
    gts = {img: g[["px1", "py1", "px2", "py2"]].to_numpy() for img, g in df.groupby("image")}
    if args.max_images:
        gts = dict(list(gts.items())[:args.max_images])
    candidates = [("yolo11n_coco_cow", config.PRETRAINED_DIR / "yolo11n.pt", [19]),
                  ("yolo11n_coco_any_animal", config.PRETRAINED_DIR / "yolo11n.pt", COCO_ANIMALS),
                  ("yolov8n_coco_cow", config.PRETRAINED_DIR / "yolov8n.pt", [19]),
                  ("yolov8n_coco_any_animal", config.PRETRAINED_DIR / "yolov8n.pt", COCO_ANIMALS)]
    if config.FINETUNED_DETECTOR.exists():
        candidates.insert(0, ("cbvd_finetuned_yolo11n_416", config.FINETUNED_DETECTOR, None, 416))
    if OLD_FINETUNED.exists():
        candidates.append(("old_finetuned_yolo11n_LEAKY", OLD_FINETUNED, None))
    if args.only:
        candidates = [c for c in candidates if args.only in c[0]]
    rp = config.REPORTS_DIR / f"detector_eval_{args.split}.json"
    results = json.loads(rp.read_text())["results"] if (args.only and rp.exists()) else {}
    imgs = list(gts)
    for name, w, classes, *rest in candidates:
        imgsz = rest[0] if rest else 640  # COCO baselines at their native 640
        model = YOLO(str(w))
        preds, t0 = {}, time.time()
        for i in range(0, len(imgs), config.VIDEO_BATCH):
            batch = imgs[i:i + config.VIDEO_BATCH]
            res = model.predict([cv2.imread(p) for p in batch], imgsz=imgsz, conf=0.01,
                                classes=classes, verbose=False, device="cpu")
            for p, r in zip(batch, res):
                b = r.boxes
                preds[p] = np.hstack([b.xyxy.numpy(), b.conf.numpy()[:, None]]) if len(b) else np.zeros((0, 5))
        el = time.time() - t0
        conf_thr = config.DETECT_CONF if Path(w) == config.YOLO_WEIGHTS else 0.25
        results[name] = evaluate(preds, gts, conf_thr=conf_thr) | dict(weights=str(w), classes=classes,
                                                     ms_per_image=round(el / len(imgs) * 1000, 1), imgsz=imgsz,
                                                     model_names=model.names if classes is None else None)
        print(name, results[name], flush=True)
    out = dict(split=args.split, results=results, in_use=str(config.YOLO_WEIGHTS),
               caveats=["Confidence threshold of the deployed detector (0.30) was chosen on VAL videos; other rows use 0.25.",
                        "GT boxes may omit partially visible cows; precision is a lower bound for all detectors.",
                        "old_finetuned_yolo11n_LEAKY was trained on a random per-image split of all CBVD keyframes "
                        "(previous project); it has seen these test videos, so its scores are optimistic."])
    rp.write_text(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
