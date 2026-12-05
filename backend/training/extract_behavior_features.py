"""Embed every usable CBVD-5 box once and cache it (data/cache/cbvd_crop_emb.npz).

Each keyframe JPEG is decoded once; all of its boxes are cropped and embedded in batches.
Usage: python -m backend.training.extract_behavior_features [--limit N]   (N = pilot on N keyframes)
"""
import argparse
import hashlib
import json
import time

import cv2
import numpy as np
import pandas as pd

from backend import config
from backend.models.behavior import CropEmbedder, crop_boxes

CACHE = config.CACHE_DIR / "cbvd_crop_emb.npz"


def manifest_key(df):
    return hashlib.sha1("|".join(f"{r.image}:{r.px1}:{r.py1}:{r.px2}:{r.py2}" for r in df.itertuples()).encode()).hexdigest()


def load_boxes():
    df = pd.read_csv(config.MANIFEST_DIR / "cbvd_boxes.csv")
    return df[df.usable].reset_index(drop=True)


def load_cache():
    df = load_boxes()
    z = np.load(CACHE, allow_pickle=False)
    if str(z["key"]) != manifest_key(df):
        raise RuntimeError("behaviour cache is stale; re-run extract_behavior_features")
    return df, z["emb"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    df = load_boxes()
    if args.limit:
        df = df[df.image.isin(df.image.unique()[:args.limit])].reset_index(drop=True)
    key = manifest_key(df)
    if not args.limit and CACHE.exists() and str(np.load(CACHE)["key"]) == key:
        print("cache up to date", CACHE)
        return
    emb = CropEmbedder()
    t0 = time.time()
    out = np.zeros((len(df), 1280), np.float16)
    groups = df.groupby("image").indices
    for k, (img, idx) in enumerate(groups.items()):
        rgb = cv2.cvtColor(cv2.imread(img), cv2.COLOR_BGR2RGB)
        crops = crop_boxes(rgb, df.loc[idx, ["px1", "py1", "px2", "py2"]].to_numpy())
        out[idx] = emb(crops)
        if k % 200 == 0:
            el = time.time() - t0
            print(f"{k}/{len(groups)} keyframes, {idx.max() + 1} boxes, {el:.0f}s, "
                  f"{el / max(1, sum(len(v) for v in list(groups.values())[:k + 1])) * 1000:.1f} ms/box", flush=True)
    el = time.time() - t0
    meta = dict(boxes=len(df), keyframes=len(groups), seconds=round(el, 1), ms_per_box=round(el / len(df) * 1000, 2),
                backbone=emb.name, imgsz=config.BEHAVIOR_IMGSZ)
    print(meta)
    if not args.limit:
        np.savez_compressed(CACHE, key=key, emb=out)
        CACHE.with_suffix(".json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
