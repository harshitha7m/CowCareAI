"""Build the CBVD-5 box manifest and a leakage-aware split (read-only on the dataset).

Facts established in the audit (see docs/DATA_DECISIONS.md):
  * annotations/ava_{train,val}_v2.1.csv hold 25,324 unique boxes on 3,199 keyframes of
    537 videos (timestamps 2..7 s). ava_test_v2.1.csv is ava_val duplicated twice, so the
    shipped test split is NOT independent; 5 videos occur in both train and val.
  * Every box carries a posture label (stand / lying) and optionally one activity label
    (foraging / drinking water / rumination). Labels are therefore multi-label; the old
    single-folder crop dataset assigned the same crop to two classes.
  * Entity id is always 1 -> no identity/track annotations.
  * Videos come from fixed cameras in ID blocks of ~98 (visible camera overlay); one farm.

Outputs (data/manifests/):
  cbvd_boxes.csv  one row per box: video, keyframe, pixel box, posture, activity,
                  primary_behavior (activity if present else posture), camera_block, split
  cbvd_summary.json
Split: within each camera block, contiguous video-ID ranges -> 70% train / 15% val / 15% test.
"""
import json

import numpy as np
import pandas as pd
from PIL import Image

from backend import config

AVA_LABELS = {1: "stand", 2: "lying", 3: "foraging", 4: "drinking", 5: "rumination"}
PRIMARY = {"stand": "Standing", "lying": "Lying_Down", "foraging": "Foraging", "drinking": "Drinking_Water",
           "rumination": "Rumination"}
W, H = 1920, 1080


def camera_block(vid):
    return int(min((vid - 1) // 98, 6))


def main():
    root = config.CBVD_ROOT
    cols = ["vid", "ts", "x1", "y1", "x2", "y2", "act", "eid"]
    frames = []
    for s in ("train", "val"):
        d = pd.read_csv(root / "annotations" / f"ava_{s}_v2.1.csv", header=None, names=cols)
        d["ava_split"] = s
        frames.append(d)
    a = pd.concat(frames)
    key = ["vid", "ts", "x1", "y1", "x2", "y2"]
    boxes = a.groupby(key).agg(acts=("act", lambda s: sorted(set(s))), ava_split=("ava_split", "first")).reset_index()

    def posture(acts):
        p = [AVA_LABELS[x] for x in acts if x in (1, 2)]
        return p[0] if len(p) == 1 else ("conflict" if len(p) > 1 else "none")

    def activity(acts):
        p = [AVA_LABELS[x] for x in acts if x in (3, 4, 5)]
        return p[0] if len(p) == 1 else ("multiple" if len(p) > 1 else "none")

    boxes["posture"] = boxes.acts.map(posture)
    boxes["activity"] = boxes.acts.map(activity)
    boxes["primary_behavior"] = [PRIMARY[ac] if ac in PRIMARY else (PRIMARY[po] if po in PRIMARY else "")
                                 for po, ac in zip(boxes.posture, boxes.activity)]
    boxes["labels"] = boxes.acts.map(lambda s: "+".join(AVA_LABELS[x] for x in s))
    boxes = boxes.drop(columns="acts")
    # pixel coordinates (clipped to the frame)
    boxes["px1"] = (boxes.x1.clip(0, 1) * W).round(1)
    boxes["py1"] = (boxes.y1.clip(0, 1) * H).round(1)
    boxes["px2"] = (boxes.x2.clip(0, 1) * W).round(1)
    boxes["py2"] = (boxes.y2.clip(0, 1) * H).round(1)
    boxes["valid_box"] = ((boxes.px2 - boxes.px1) > 4) & ((boxes.py2 - boxes.py1) > 4)
    boxes["image"] = [str(root / "labelframes" / "labelframes" / f"{v}_{t:05d}.jpg") for v, t in zip(boxes.vid, boxes.ts)]
    imgs = boxes.image.unique()
    exists = {p: Path_exists(p) for p in imgs}
    boxes["image_exists"] = boxes.image.map(exists)
    sizes = {p: Image.open(p).size for p in imgs[:50] if exists[p]}
    boxes["camera_block"] = boxes.vid.map(camera_block)

    # contiguous split inside each camera block
    split = {}
    for cam, g in boxes.groupby("camera_block"):
        vids = np.sort(g.vid.unique())
        n = len(vids)
        n_te, n_va = max(1, round(0.15 * n)), max(1, round(0.15 * n))
        for i, v in enumerate(vids):
            split[v] = "test" if i >= n - n_te else ("val" if i >= n - n_te - n_va else "train")
    boxes["split"] = boxes.vid.map(split)
    # usable for training: valid box, image exists, unambiguous posture
    boxes["usable"] = boxes.valid_box & boxes.image_exists & boxes.posture.isin(["stand", "lying"]) \
        & (boxes.activity != "multiple")

    md = config.MANIFEST_DIR
    boxes.to_csv(md / "cbvd_boxes.csv", index=False)
    u = boxes[boxes.usable]

    def flat(s):
        return {"|".join(map(str, k)) if isinstance(k, tuple) else str(k): int(v) for k, v in s.items()}

    summary = dict(
        boxes=len(boxes), usable_boxes=len(u), keyframes=int(boxes.groupby(["vid", "ts"]).ngroups),
        videos=int(boxes.vid.nunique()), images_missing=int((~boxes.image_exists).sum()),
        invalid_boxes=int((~boxes.valid_box).sum()), posture_conflicts=int((boxes.posture == "conflict").sum()),
        posture_missing=int((boxes.posture == "none").sum()), label_combos=flat(boxes["labels"].value_counts()),
        sample_image_sizes=sorted({f"{w}x{h}" for w, h in sizes.values()}),
        videos_per_split=flat(boxes.groupby("split").vid.nunique()),
        primary_by_split=flat(u.groupby(["split", "primary_behavior"]).size()),
        posture_by_split=flat(u.groupby(["split", "posture"]).size()),
        activity_by_split=flat(u.groupby(["split", "activity"]).size()),
        primary_by_camera=flat(u.groupby(["camera_block", "primary_behavior"]).size()),
        videos_per_camera=flat(boxes.groupby("camera_block").vid.nunique()),
    )
    (md / "cbvd_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def Path_exists(p):
    from pathlib import Path
    return Path(p).exists()


if __name__ == "__main__":
    main()
