"""Extract and cache per-window audio features once (handcrafted + Cnn14 embeddings).

Cache: data/cache/audio_<manifest>.npz, keyed by the manifest's file paths + MD5s,
so re-running training never re-decodes audio unless the manifest changed.

Usage: python -m backend.training.extract_audio_features [bovinetalk_annotated cowrumia ...]
"""
import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd

from backend import config
from backend.models.audio_features import Embedder, degrade_g711, handcrafted, load_audio, make_windows, rms_db


def manifest_key(df):
    col = df["md5"] if "md5" in df else df["path"]
    return hashlib.sha1(("|".join(df.path) + "|".join(col.astype(str))).encode()).hexdigest()


def cache_path(name, variant=""):
    return config.CACHE_DIR / f"audio_{name}{'_' + variant if variant else ''}.npz"


def load_cache(name, variant=""):
    df = pd.read_csv(config.MANIFEST_DIR / f"{name}.csv", dtype={"cow_id": str})
    z = np.load(cache_path(name, variant), allow_pickle=False)
    if str(z["key"]) != manifest_key(df):
        raise RuntimeError(f"cache for {name} is stale; re-run extract_audio_features")
    return df, z


def extract(name, embedder, variant=""):
    """variant '' = original audio; 'g711' = simulated CCTV microphone channel (8 kHz G.711)."""
    df = pd.read_csv(config.MANIFEST_DIR / f"{name}.csv", dtype={"cow_id": str})
    key = manifest_key(df)
    cp = cache_path(name, variant)
    if cp.exists() and str(np.load(cp)["key"]) == key:
        print(f"[{name}] cache up to date: {cp}")
        return
    t0 = time.time()
    clip, start, level, hand, emb = [], [], [], [], []
    for i, p in enumerate(df.path):
        y = load_audio(p)
        W, s = make_windows(degrade_g711(y) if variant == "g711" else y)
        clip += [i] * len(W)
        start.append(s)
        level.append(rms_db(W))
        hand.append(np.stack([handcrafted(w) for w in W]))
        emb.append(embedder(W))
        if i % 100 == 0:
            print(f"[{name}] {i}/{len(df)} clips, {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(cp, key=key, clip=np.array(clip), start=np.concatenate(start), rms_db=np.concatenate(level),
                        hand=np.concatenate(hand), emb=np.concatenate(emb).astype(np.float32))
    meta = dict(manifest=name, variant=variant or "original", clips=len(df), windows=len(clip), seconds=round(time.time() - t0, 1),
                window_s=config.AUDIO_WINDOW_S, hop_s=config.AUDIO_HOP_S, sr=config.AUDIO_SR)
    cp.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(meta)


if __name__ == "__main__":
    args = sys.argv[1:]
    variant = ""
    if "--g711" in args:
        args.remove("--g711")
        variant = "g711"
    names = args or ["bovinetalk_annotated", "cowrumia", "bovinetalk_unverified"]
    emb = Embedder()
    for n in names:
        extract(n, emb, variant)
