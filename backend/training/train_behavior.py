"""Train behaviour heads on cached frozen EfficientNet-B0 crop embeddings.

Heads
  primary  : 5 classes Standing / Lying_Down / Foraging / Drinking_Water / Rumination
             (= activity label if present, else posture) - the dashboard label
  posture  : stand / lying
  activity : none / foraging / drinking / rumination
Protocol
  * hyper-parameters (model type, C / alpha) chosen on VAL videos only
  * refit on TRAIN+VAL, evaluate once on TEST videos (contiguous ID ranges per camera)
  * diagnostic: leave-one-camera-out on TRAIN+VAL for the primary head (unseen viewpoint)
  * grouped bootstrap CI over test videos
Usage: python -m backend.training.train_behavior
"""
import json
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backend import config
from backend.models.behavior import LabeledClassifier
from backend.training.extract_behavior_features import load_cache

HEADS = {"primary": "primary_behavior", "posture": "posture", "activity": "activity"}


def candidates():
    for C in (0.01, 0.1, 1.0):
        yield f"logreg_C{C}", lambda C=C: LabeledClassifier(make_pipeline(
            StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000)))
    for a in (1e-3, 1e-2):
        yield f"mlp256_alpha{a}", lambda a=a: LabeledClassifier(make_pipeline(
            StandardScaler(), MLPClassifier((256,), alpha=a, early_stopping=True, validation_fraction=0.1,
                                            max_iter=200, random_state=config.SEED)))


def evaluate(y, pred, labels):
    pr, rc, f1, sup = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    return dict(n=int(len(y)), accuracy=float(np.mean(y == pred)), balanced_accuracy=float(balanced_accuracy_score(y, pred)),
                macro_f1=float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
                per_class={l: dict(precision=float(pr[i]), recall=float(rc[i]), f1=float(f1[i]), support=int(sup[i]))
                           for i, l in enumerate(labels)},
                confusion_matrix=dict(labels=list(labels), matrix=confusion_matrix(y, pred, labels=labels).tolist()))


def bootstrap(y, pred, groups, labels, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.nonzero(groups == g)[0] for g in ug}
    v = []
    for _ in range(n):
        s = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        v.append(f1_score(y[s], pred[s], labels=labels, average="macro", zero_division=0))
    return {"macro_f1": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}


def main():
    t0 = time.time()
    df, emb = load_cache()
    X = emb.astype(np.float32)
    sp = df.split.to_numpy()
    tr, va, te = sp == "train", sp == "val", sp == "test"
    trva = tr | va
    heads, report = {}, dict(selection={}, test={}, loco={}, bootstrap={})
    for head, col in HEADS.items():
        y = df[col].astype(str).to_numpy()
        labels = sorted(set(y))
        best = None
        for name, make in candidates():
            ts = time.time()
            m = make().fit(X[tr], y[tr])
            f1 = f1_score(y[va], m.predict(X[va]), labels=labels, average="macro")
            report["selection"].setdefault(head, []).append(dict(model=name, val_macro_f1=float(f1),
                                                                 fit_s=round(time.time() - ts, 1)))
            print(f"  {head:8s} {name:18s} val macroF1={f1:.3f} ({time.time() - ts:.0f}s)", flush=True)
            if best is None or f1 > best[1]:
                best = (name, f1, make)
        final = best[2]().fit(X[trva], y[trva])
        pred = final.predict(X[te])
        report["test"][head] = evaluate(y[te], pred, labels) | dict(model=best[0])
        report["bootstrap"][head] = bootstrap(y[te], pred, df.vid.to_numpy()[te], labels)
        heads[head] = final
        print(f"{head}: chose {best[0]}; TEST macroF1={report['test'][head]['macro_f1']:.3f} "
              f"balAcc={report['test'][head]['balanced_accuracy']:.3f}", flush=True)
        if head == "primary":  # leave-one-camera-out diagnostic (train+val only, never test)
            cams = df.camera_block.to_numpy()
            for c in sorted(set(cams[trva])):
                trn, hold = trva & (cams != c), trva & (cams == c)
                m = best[2]().fit(X[trn], y[trn])
                p = m.predict(X[hold])
                report["loco"][int(c)] = dict(n=int(hold.sum()),
                                              macro_f1=float(f1_score(y[hold], p, labels=labels, average="macro",
                                                                      zero_division=0)),
                                              balanced_accuracy=float(balanced_accuracy_score(y[hold], p)))
                print(f"  LOCO camera {c}: macroF1={report['loco'][int(c)]['macro_f1']:.3f}", flush=True)
    version = datetime.now().strftime("%Y%m%d-%H%M%S")
    meta = dict(version=version, backbone="torchvision efficientnet_b0 IMAGENET1K_V1 (frozen)", imgsz=config.BEHAVIOR_IMGSZ,
                crop_context=0.10, heads={h: dict(model=report["test"][h]["model"], classes=list(heads[h].classes_))
                                          for h in heads},
                split="within each camera block: contiguous video-ID ranges 70/15/15 (train/val/test)",
                n_boxes=dict(train=int(tr.sum()), val=int(va.sum()), test=int(te.sum())),
                n_videos=dict(train=int(df.vid[tr].nunique()), val=int(df.vid[va].nunique()), test=int(df.vid[te].nunique())),
                sklearn=sklearn.__version__)
    out = config.MODELS_DIR / "behavior"
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(**heads, meta=meta), out / "heads.joblib")
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    report.update(meta=meta, runtime_s=round(time.time() - t0, 1))
    (config.REPORTS_DIR / "behavior_report.json").write_text(json.dumps(report, indent=2))
    print("saved", out, "runtime", report["runtime_s"], "s")


if __name__ == "__main__":
    main()
