"""Train the two audio classifiers on cached window features (fast, CPU-only).

Tasks
  call_type : BovineTalk HFC vs LFC.  Groups = cow (each cow = one recording session).
  stress    : CowRumIA stressed vs calm. Groups = clips sharing audio (no animal IDs exist).

Protocol (no test data is touched until the final, single evaluation):
  1. 5-fold grouped CV on the TRAIN split compares feature sets (handcrafted vs Cnn14
     embedding) and regularisation strengths. Window predictions are averaged per clip.
  2. Best config by out-of-fold ROC-AUC; decision threshold tuned on the same OOF
     predictions (max macro-F1). Scaler/classifier are fit inside each fold only.
  3. Refit on all TRAIN clips, evaluate once on the held-out TEST split.
  4. A duration-only baseline quantifies how much a trivial shortcut can achieve.

Usage: python -m backend.training.train_audio call_type|stress [--include-bt-copies]
"""
import argparse
import json
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support,
                             roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backend import config
from backend.training.extract_audio_features import cache_path, load_cache

TASKS = {
    "call_type": dict(manifest="bovinetalk_annotated", positive="HFC", negative="LFC", group="cow_id"),
    "stress": dict(manifest="cowrumia", positive="stressed", negative="calm", group="shared_group"),
}
C_GRID = [0.001, 0.01, 0.1, 1.0]


def clip_probs(model, X, clip_ids, clips):
    p = model.predict_proba(X)[:, 1]
    s = pd.Series(p).groupby(clip_ids).mean()
    return s.reindex(clips).to_numpy()


def make_model(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))


def metrics(y, p, thr, names):
    pred = (p >= thr).astype(int)
    pr, rc, f1, sup = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    return dict(
        n=int(len(y)), threshold=float(thr),
        accuracy=float((pred == y).mean()), balanced_accuracy=float(balanced_accuracy_score(y, pred)),
        macro_f1=float(f1_score(y, pred, average="macro", zero_division=0)),
        roc_auc=float(roc_auc_score(y, p)) if len(set(y)) > 1 else None,
        per_class={names[k]: dict(precision=float(pr[k]), recall=float(rc[k]), f1=float(f1[k]), support=int(sup[k]))
                   for k in (0, 1)},
        confusion_matrix=dict(labels=[names[0], names[1]], matrix=confusion_matrix(y, pred, labels=[0, 1]).tolist()),
    )


def group_bootstrap(y, p, thr, groups, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    g = pd.Series(groups).astype(str).to_numpy()
    ug = np.unique(g)
    idx = {k: np.nonzero(g == k)[0] for k in ug}
    out = {"macro_f1": [], "balanced_accuracy": []}
    for _ in range(n):
        sel = np.concatenate([idx[k] for k in rng.choice(ug, len(ug), replace=True)])
        if len(set(y[sel])) < 2:
            continue
        pred = (p[sel] >= thr).astype(int)
        out["macro_f1"].append(f1_score(y[sel], pred, average="macro", zero_division=0))
        out["balanced_accuracy"].append(balanced_accuracy_score(y[sel], pred))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=TASKS)
    ap.add_argument("--augment-g711", action="store_true",
                    help="also train on simulated CCTV audio (8 kHz G.711; needs extract_audio_features --g711)")
    ap.add_argument("--include-bt-copies", action="store_true",
                    help="stress only: add the 25 CowRumIA clips that are BovineTalk copies to TRAIN (sensitivity run)")
    args = ap.parse_args()
    t0 = time.time()
    T = TASKS[args.task]
    df, z = load_cache(T["manifest"])
    df = df.copy()
    if args.task == "stress" and args.include_bt_copies:
        df.loc[df.split == "excluded", "split"] = "train"
    names = {0: T["negative"], 1: T["positive"]}
    df["y"] = (df.label == T["positive"]).astype(int)
    groups_all = df[T["group"]].astype(str).to_numpy()
    feats = {"handcrafted": z["hand"], "cnn14": z["emb"]}
    win_clip = z["clip"]
    cond = np.zeros(len(win_clip), int)          # 0 = original audio, 1 = simulated CCTV (G.711) audio
    has_g711 = cache_path(T["manifest"], "g711").exists()
    if args.augment_g711 and not has_g711:
        raise SystemExit("run: python -m backend.training.extract_audio_features --g711 " + T["manifest"])
    if has_g711:
        _, z2 = load_cache(T["manifest"], "g711")
        assert np.array_equal(z2["clip"], z["clip"]), "G.711 windows do not align with the original windows"
        feats = {"handcrafted": np.concatenate([z["hand"], z2["hand"]]), "cnn14": np.concatenate([z["emb"], z2["emb"]])}
        win_clip = np.concatenate([z["clip"], z2["clip"]])
        cond = np.concatenate([cond, np.ones(len(z2["clip"]), int)])
    train_conds = [0, 1] if args.augment_g711 else [0]
    eval_conds = [0, 1] if has_g711 else [0]

    tr = np.nonzero((df.split == "train").to_numpy())[0]
    te = np.nonzero((df.split == "test").to_numpy())[0]
    y = df.y.to_numpy()
    print(f"task={args.task} train clips={len(tr)} test clips={len(te)} pos(train)={y[tr].sum()} pos(test)={y[te].sum()}")

    # ---- 1. grouped CV on TRAIN only ----
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=config.SEED)
    folds = list(sgkf.split(tr, y[tr], groups_all[tr]))
    cv_rows, oof_store = [], {}
    for fname, X in feats.items():
        for C in C_GRID:
            oofs = {c: np.zeros(len(tr)) for c in eval_conds}
            for ftr, fva in folds:
                ctr, cva = tr[ftr], tr[fva]
                wmask = np.isin(win_clip, ctr) & np.isin(cond, train_conds)
                m = make_model(C).fit(X[wmask], y[win_clip[wmask]])
                for c in eval_conds:
                    vmask = np.isin(win_clip, cva) & (cond == c)
                    oofs[c][fva] = clip_probs(m, X[vmask], win_clip[vmask], cva)
            aucs = {c: roc_auc_score(y[tr], oofs[c]) for c in eval_conds}
            # selection criterion: original audio only, or the mean over original + CCTV audio when augmenting
            auc = float(np.mean([aucs[c] for c in train_conds]))
            oof = oofs[0]
            cv_rows.append(dict(features=fname, C=C, oof_roc_auc=auc, oof_auc_original=aucs[0],
                                oof_auc_cctv_g711=aucs.get(1),
                                oof_macro_f1_at_0_5=f1_score(y[tr], oof >= 0.5, average="macro"),
                                oof_bal_acc_at_0_5=balanced_accuracy_score(y[tr], oof >= 0.5)))
            oof_store[(fname, C)] = oofs
            print(f"  CV {fname:11s} C={C:<6} AUC={auc:.3f} macroF1@0.5={cv_rows[-1]['oof_macro_f1_at_0_5']:.3f}",
                  flush=True)
    # duration-only shortcut baseline (clip level)
    dur = np.log(df.duration_s.to_numpy()).reshape(-1, 1)
    oof_d = np.zeros(len(tr))
    for ftr, fva in folds:
        m = make_model(1.0).fit(dur[tr[ftr]], y[tr[ftr]])
        oof_d[fva] = m.predict_proba(dur[tr[fva]])[:, 1]
    cv_rows.append(dict(features="duration_only_baseline", C=1.0, oof_roc_auc=roc_auc_score(y[tr], oof_d),
                        oof_macro_f1_at_0_5=f1_score(y[tr], oof_d >= 0.5, average="macro"),
                        oof_bal_acc_at_0_5=balanced_accuracy_score(y[tr], oof_d >= 0.5)))
    cv = pd.DataFrame(cv_rows)
    model_rows = cv[cv.features != "duration_only_baseline"]
    best = model_rows.sort_values(["oof_roc_auc", "C"], ascending=[False, True]).iloc[0]
    bf, bC = best.features, float(best.C)

    # ---- 2. threshold from OOF predictions (train only) ----
    oofs = oof_store[(bf, bC)]
    oof = oofs[0]
    y_thr = np.concatenate([y[tr]] * len(train_conds))
    p_thr = np.concatenate([oofs[c] for c in train_conds])
    grid = np.round(np.arange(0.2, 0.81, 0.01), 2)
    f1s = [f1_score(y_thr, p_thr >= g, average="macro") for g in grid]
    thr = float(grid[int(np.argmax(f1s))])
    print(f"best: {bf} C={bC} OOF AUC={best.oof_roc_auc:.3f}; tuned threshold={thr}")

    # ---- 3. refit on all TRAIN, evaluate once on TEST ----
    X = feats[bf]
    wtr = np.isin(win_clip, tr) & np.isin(cond, train_conds)
    final = make_model(bC).fit(X[wtr], y[win_clip[wtr]])
    wte = np.isin(win_clip, te) & (cond == 0)
    p_te = clip_probs(final, X[wte], win_clip[wte], te)
    test = metrics(y[te], p_te, thr, names)
    if 1 in eval_conds:   # same TEST clips through a simulated CCTV microphone channel
        wte_g = np.isin(win_clip, te) & (cond == 1)
        test["cctv_g711_simulated"] = metrics(y[te], clip_probs(final, X[wte_g], win_clip[wte_g], te), thr, names)
    test["at_threshold_0_5"] = metrics(y[te], p_te, 0.5, names)
    test["bootstrap_95ci_grouped"] = group_bootstrap(y[te], p_te, thr, groups_all[te])
    dmodel = make_model(1.0).fit(dur[tr], y[tr])
    test_dur = metrics(y[te], dmodel.predict_proba(dur[te])[:, 1], 0.5, names)
    oof_metrics = metrics(y[tr], oof, thr, names)

    breakdown_col = "cow_id" if args.task == "call_type" else "source_prefix"
    bd = pd.DataFrame({breakdown_col: df[breakdown_col].to_numpy()[te], "y": y[te], "p": p_te})
    bd["correct"] = (bd.p >= thr).astype(int) == bd.y
    breakdown = bd.groupby(breakdown_col).agg(n=("y", "size"), positives=("y", "sum"),
                                              accuracy=("correct", "mean")).reset_index().to_dict("records")

    # ---- 4. save ----
    tag = args.task + ("_with_bt_copies" if args.include_bt_copies else "") + ("_g711aug" if args.augment_g711 else "")
    out_dir = config.MODELS_DIR / f"audio_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    version = datetime.now().strftime("%Y%m%d-%H%M%S")
    meta = dict(
        task=args.task, version=version, features=bf, C=bC, threshold=thr,
        labels={"0": names[0], "1": names[1]}, positive_label=names[1],
        window_s=config.AUDIO_WINDOW_S, hop_s=config.AUDIO_HOP_S, sample_rate=config.AUDIO_SR,
        aggregation="mean of window probabilities per clip",
        manifest=T["manifest"], group_column=T["group"], include_bt_copies=args.include_bt_copies,
        trained_on="original + simulated CCTV (8 kHz G.711) audio" if args.augment_g711 else "original audio",
        n_train_clips=int(len(tr)), n_test_clips=int(len(te)),
        train_groups=sorted(set(groups_all[tr])) if args.task == "call_type" else int(len(set(groups_all[tr]))),
        test_groups=sorted(set(groups_all[te])) if args.task == "call_type" else int(len(set(groups_all[te]))),
        sklearn=sklearn.__version__,
    )
    joblib.dump(dict(model=final, meta=meta), out_dir / "model.joblib")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    report = dict(meta=meta, cv=cv.to_dict("records"), oof_train_metrics=oof_metrics, test_metrics=test,
                  duration_only_baseline_test=test_duration_note(test_dur), test_breakdown=breakdown,
                  runtime_s=round(time.time() - t0, 1))
    rp = config.REPORTS_DIR / f"audio_{tag}_report.json"
    rp.write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(dict(test=dict((k, test[k]) for k in ("macro_f1", "balanced_accuracy", "roc_auc", "per_class",
                                                            "confusion_matrix", "bootstrap_95ci_grouped")),
                          duration_only_test_macro_f1=test_dur["macro_f1"],
                          duration_only_test_auc=test_dur["roc_auc"],
                          cctv_g711_test={k: test["cctv_g711_simulated"][k] for k in ("macro_f1", "balanced_accuracy", "roc_auc")}
                          if "cctv_g711_simulated" in test else None, runtime_s=report["runtime_s"]), indent=1))
    print("saved", out_dir, rp)


def test_duration_note(m):
    m = dict(m)
    m["note"] = "logistic regression on log(clip duration) only - a shortcut, not a usable model"
    return m


if __name__ == "__main__":
    main()
