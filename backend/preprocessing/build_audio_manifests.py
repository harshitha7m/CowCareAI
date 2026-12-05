"""Build verified audio manifests for BovineTalk (HFC/LFC) and CowRumIA (stress/calm).

Read-only on the datasets. Writes CSV manifests to data/manifests/:
  bovinetalk_annotated.csv   rows from out.txt matched to a readable WAV (the supervised set)
  bovinetalk_unverified.csv  WAVs with no out.txt row (kept separate, never used as labels)
  cowrumia.csv               all 624 clips with original label, binary label, provenance flags
  audio_shared_pairs.csv     every pair of clips (within or across datasets) that share audio
  audio_manifest_summary.json

Splits (stored in the manifests so every training run uses the same ones):
  BovineTalk - grouped by cow (each cow was recorded in one session); 4 test cows held out.
  CowRumIA   - no animal IDs exist; StratifiedGroupKFold with groups = clips sharing audio,
               fold 0 = test. Clips that are copies of BovineTalk recordings are excluded
               by default (include_default = False), see docs/DATA_DECISIONS.md.

Usage: python -m backend.preprocessing.build_audio_manifests
"""
import hashlib
from pathlib import Path
import io
import json
import re

import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.model_selection import StratifiedGroupKFold

from backend import config
from backend.preprocessing.audio_fingerprint import connected_groups, find_shared_audio

CR_LABELS = {  # folder -> (README class name, binary label, subgroup)
    "engorda_estres": ("estres_engorda", "stressed", "beef"),
    "engorda_no_estres": ("no_estres_engorda", "calm", "beef"),
    "leche_estres/leche_estres": ("estres_leche", "stressed", "dairy_adult"),
    "leche_estres/Becerra_estres": ("estres_leche", "stressed", "dairy_calf"),
    "leche_no_estres": ("no_estres_leche", "calm", "dairy"),
}


def _flat(series):
    return {"|".join(map(str, k)): int(v) for k, v in series.items()}


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def audio_info(path):
    try:
        i = sf.info(str(path))
        return dict(readable=True, samplerate=i.samplerate, channels=i.channels,
                    duration_s=round(i.frames / i.samplerate, 6))
    except Exception as e:
        return dict(readable=False, error=str(e)[:200])


def build_bovinetalk():
    root = config.BOVINETALK_ROOT
    annotated, wav_files = [], []
    for folder in sorted(p for p in root.glob("COWS */COW ID*/*") if p.is_dir()):
        date = folder.parents[1].name.replace("COWS ", "")
        cow = re.sub(r"\D", "", folder.parent.name)
        folder_type = "HFC" if "HFC" in folder.name else "LFC"
        files = {p.name: p for p in folder.iterdir() if p.is_file() and p.name != "out.txt"}
        wav_files += [(p, date, cow, folder_type) for p in files.values()]
        table = folder / "out.txt"
        if not table.exists():
            continue
        t = pd.read_csv(io.StringIO(table.read_text(encoding="utf-8", errors="replace")))
        t.columns = [c.strip() for c in t.columns]
        for _, r in t.iterrows():
            name = str(r["file"]).strip()
            label = str(r["Call type"]).strip()
            p = files.get(name)
            annotated.append(dict(path=str(p) if p else "", file=name, date=date, cow_id=cow,
                                  session=f"{date}|{cow}", folder_label=folder_type, label=label,
                                  missing_file=p is None, sound_duration_annot=r.get("sound duration")))
    ann = pd.DataFrame(annotated)
    ann = ann[~ann.missing_file].copy()
    assert (ann.label == ann.folder_label).all(), "Call type column disagrees with folder"
    ann = pd.concat([ann.reset_index(drop=True),
                     pd.DataFrame([audio_info(p) for p in ann.path])], axis=1)
    ann["md5"] = [md5(Path(p)) for p in ann.path]
    assert ann.path.is_unique, "duplicate references in out.txt"
    assert ann.readable.all()
    referenced = set(ann.path)
    unv = pd.DataFrame([dict(path=str(p), file=p.name, date=d, cow_id=c, folder_label=ft,
                             reason="no out.txt in folder" if not (p.parent / "out.txt").exists()
                             else "filename not referenced in out.txt", **audio_info(p))
                        for p, d, c, ft in wav_files if str(p) not in referenced])
    return ann, unv


def split_bovinetalk(ann, n_test_cows=4):
    """Pick held-out test cows so the test set has a realistic HFC/LFC mix."""
    cows = sorted(ann.cow_id.unique())
    overall = (ann.label == "LFC").mean()
    rng = np.random.default_rng(config.SEED)
    for _ in range(10000):
        test = list(rng.choice(cows, n_test_cows, replace=False))
        sub = ann[ann.cow_id.isin(test)]
        n_lfc = (sub.label == "LFC").sum()
        if n_lfc >= 25 and abs((sub.label == "LFC").mean() - overall) < 0.04:
            break
    ann["split"] = np.where(ann.cow_id.isin(test), "test", "train")
    return ann, sorted(test)


def build_cowrumia():
    root = config.COWRUMIA_ROOT
    rows = []
    for folder, (orig, binary, sub) in CR_LABELS.items():
        for p in sorted((root / folder).glob("*.wav")):
            stem = re.sub(r"\s*\(\d+\)$", "", p.stem)
            rows.append(dict(path=str(p), file=p.name, folder=folder, original_label=orig, label=binary,
                             subgroup=sub, source_prefix="_".join(stem.split("_")[:-1]),
                             **audio_info(p), md5=md5(p)))
    return pd.DataFrame(rows)


def main():
    ann, unv = build_bovinetalk()
    ann, test_cows = split_bovinetalk(ann)
    cr = build_cowrumia()

    # shared-audio detection across BOTH datasets (all readable clips)
    all_paths = list(ann.path) + list(unv.path) + list(cr.path)
    origin = ["bt_annotated"] * len(ann) + ["bt_unverified"] * len(unv) + ["cowrumia"] * len(cr)
    pairs = find_shared_audio(all_paths)
    pair_df = pd.DataFrame([dict(file_a=all_paths[a], file_b=all_paths[b], origin_a=origin[a], origin_b=origin[b],
                                 ber=round(ber, 3), overlap_s=round(ov, 3)) for a, b, ber, ov in pairs])
    off = len(ann) + len(unv)
    bt_match = {}
    for a, b, *_ in pairs:
        for x, y in ((a, b), (b, a)):
            if origin[x] == "cowrumia" and origin[y].startswith("bt"):
                bt_match[x - off] = all_paths[y]
    cr["bovinetalk_copy_of"] = [bt_match.get(i, "") for i in range(len(cr))]
    cr["include_default"] = cr.bovinetalk_copy_of == ""
    cr_pairs = [(a - off, b - off) for a, b, *_ in pairs if a >= off and b >= off]
    cr["shared_group"] = connected_groups(len(cr), cr_pairs)
    cr["byte_duplicate_of_other"] = cr.duplicated("md5", keep=False)

    cr["split"] = "excluded"
    inc = cr[cr.include_default]
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=config.SEED)
    _, test_idx = next(sgkf.split(inc, inc.label, inc.shared_group))
    cr.loc[inc.index, "split"] = "train"
    cr.loc[inc.index[test_idx], "split"] = "test"

    md = config.MANIFEST_DIR
    ann.to_csv(md / "bovinetalk_annotated.csv", index=False)
    unv.to_csv(md / "bovinetalk_unverified.csv", index=False)
    cr.to_csv(md / "cowrumia.csv", index=False)
    pair_df.to_csv(md / "audio_shared_pairs.csv", index=False)

    summary = dict(
        bovinetalk=dict(annotated=len(ann), unverified=len(unv), cows=int(ann.cow_id.nunique()),
                        label_counts=ann.label.value_counts().to_dict(), test_cows=test_cows,
                        split_counts=ann.groupby(["split", "label"]).size().pipe(_flat),
                        samplerates=ann.samplerate.value_counts().to_dict(),
                        unverified_reasons=unv.reason.value_counts().to_dict()),
        cowrumia=dict(total=len(cr), original_label_counts=cr.original_label.value_counts().to_dict(),
                      folder_counts=cr.folder.value_counts().to_dict(),
                      binary_counts=cr.label.value_counts().to_dict(),
                      bovinetalk_copies=int((~cr.include_default).sum()),
                      bovinetalk_copies_by_folder=cr[~cr.include_default].folder.value_counts().to_dict(),
                      split_counts=cr.groupby(["split", "label"]).size().pipe(_flat),
                      shared_audio_groups_gt1=int((cr.shared_group.value_counts() > 1).sum())),
        shared_audio_pairs=dict(total=len(pair_df),
                                by_origin=pair_df.groupby(["origin_a", "origin_b"]).size()
                                .pipe(_flat) if len(pair_df) else {}),
    )
    (md / "audio_manifest_summary.json").write_text(json.dumps(summary, indent=2, default=int))
    print(json.dumps(summary, indent=2, default=int))


if __name__ == "__main__":
    main()
