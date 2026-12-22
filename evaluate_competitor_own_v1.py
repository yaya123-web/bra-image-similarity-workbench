# -*- coding: utf-8 -*-
"""Evaluate baseline/threshold and ROI diagnostic for competitor->own matching."""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
OUT = BASE / "offline_e2a/experiments/competitor_own_ranker_v1"
DS = OUT / "dataset.csv"
ROI_DIR = BASE / "offline_e2a/experiments/features_v2_jst_roi_p01_p05_p11"


def metrics(y, p, thr):
    pred = (np.asarray(p) >= thr).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    return {"threshold": float(thr), "accuracy": float(accuracy_score(y, pred)),
            "precision": float(pr), "recall": float(rc), "f1": float(f1)}


def best(y, p, min_precision=0.0):
    out = None
    for thr in np.linspace(0.05, 0.95, 181):
        m = metrics(y, p, thr)
        if m["precision"] < min_precision:
            continue
        if out is None or m["f1"] > out["f1"]:
            out = m
    return out


def main():
    d = pd.read_csv(DS, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    feature_cols = ["judged_score", "own_best_score", "score_minus_best", "gap12", "gap15", "near_n", "rank_judged", "is_top1"]
    X = d[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    y = pd.to_numeric(d["y"], errors="coerce").fillna(0).astype(int).to_numpy()
    g = (d["source_type"].astype(str) + ":" + d["source_key"].astype(str)).to_numpy()
    cv = GroupKFold(n_splits=5)

    base = X["judged_score"].to_numpy()
    logit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    hgb = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.05, max_leaf_nodes=15, random_state=42)
    p_logit = cross_val_predict(logit, X, y, groups=g, cv=cv, method="predict_proba")[:, 1]
    p_hgb = cross_val_predict(hgb, X, y, groups=g, cv=cv, method="predict_proba")[:, 1]

    report = {
        "status": "COMPETITOR_OWN_EVAL_V1",
        "n": int(len(d)), "same": int(y.sum()), "diff": int((1-y).sum()),
        "cv_auc": {
            "baseline_judged_score": float(roc_auc_score(y, base)),
            "logistic": float(roc_auc_score(y, p_logit)),
            "hist_gradient_boosting": float(roc_auc_score(y, p_hgb)),
        },
        "threshold_baseline": best(y, base),
        "threshold_baseline_precision_085": best(y, base, 0.85),
        "threshold_hgb": best(y, p_hgb),
        "threshold_hgb_precision_085": best(y, p_hgb, 0.85),
    }

    # ROI diagnostic: only 3 pairs; compute same-box cosine query vs candidate.
    man = pd.read_csv(ROI_DIR / "feature_manifest.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    feats = np.load(ROI_DIR / "features.npy")
    ok = np.load(ROI_DIR / "feature_ok.npy").astype(bool)
    rows = []
    for pid, gg in man.groupby("priority_id"):
        for box, bx in gg.groupby("box_name"):
            q = bx[bx.side == "query"]
            c = bx[bx.side == "candidate_main"]
            if len(q) != 1 or len(c) != 1:
                continue
            iq = int(q.index[0]); ic = int(c.index[0])
            if not (ok[iq] and ok[ic]):
                continue
            vq = feats[iq] / (np.linalg.norm(feats[iq]) + 1e-9)
            vc = feats[ic] / (np.linalg.norm(feats[ic]) + 1e-9)
            rows.append({"priority_id": pid, "box_name": box, "cos": float(vq @ vc)})
    roi = pd.DataFrame(rows)
    roi.to_csv(OUT / "roi_diagnostic.csv", index=False, encoding="utf-8-sig")
    report["roi_diagnostic"] = {
        "n_pairs": int(roi.priority_id.nunique()),
        "mean_cos_by_box": roi.groupby("box_name")["cos"].mean().round(4).to_dict(),
        "by_pair": roi.groupby("priority_id")["cos"].mean().round(4).to_dict(),
        "note": "Only 3 pairs; diagnostic only, not sufficient to train or claim improvement.",
    }
    (OUT / "evaluation_report_v1.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
