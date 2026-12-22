# -*- coding: utf-8 -*-
"""Offline experiment: improve competitor -> own-store similar-product matching.

Trains a lightweight ranker from human verdicts and image-score-derived features.
No production changes. No brand features. ROI features are diagnostic only.
"""
from __future__ import annotations
import hashlib, json, pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pymysql
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import server

BASE = Path(__file__).resolve().parent
OUT = BASE / "offline_e2a/experiments/competitor_own_ranker_v1"
OUT.mkdir(parents=True, exist_ok=True)
my = server.CFG["mysql"]


def conn():
    return pymysql.connect(host=my["host"], port=int(my.get("port", 3306)), user=my["user"],
                           password=my["password"], database="yingd", charset="utf8mb4",
                           cursorclass=pymysql.cursors.DictCursor)


def load_data():
    c = conn()
    try:
        with c.cursor() as cur:
            cur.execute("""
                SELECT v.source_type,v.source_key,v.own_source_key,v.verdict,v.judged_score,v.model_version,v.updated_at,
                       o.own_best_score,o.own_title_score,o.own_near_n,o.market_title,o.own_best_title,o.own_top_json,
                       o.own_best_source_key,o.opportunity_type,o.run_id
                FROM yingd.selection_opportunity_verdicts v
                LEFT JOIN yingd.selection_opportunities o
                  ON o.owner_id=v.owner_id AND o.market_source_type=v.source_type AND o.market_source_key=v.source_key
                 AND (o.own_best_source_key=v.own_source_key OR o.own_best_item_id=v.own_source_key)
                WHERE v.verdict IN ('same','diff') AND v.judged_score IS NOT NULL
                ORDER BY v.updated_at DESC
            """)
            rows = cur.fetchall()
    finally:
        c.close()
    d = pd.DataFrame(rows)
    # latest judgement per market-own pair
    d = d.sort_values("updated_at").drop_duplicates(["source_type", "source_key", "own_source_key"], keep="last").copy()
    return d


def parse_top(v):
    if not v:
        return []
    if isinstance(v, list):
        return v
    try:
        return json.loads(v)
    except Exception:
        return []


def build_features(d):
    feats = []
    for _, r in d.iterrows():
        top = parse_top(r.get("own_top_json"))
        scores = [float(x.get("score") or 0) for x in top if isinstance(x, dict)]
        scores = sorted(scores, reverse=True)
        own_key = str(r.get("own_source_key") or "")
        rank = None
        for i, x in enumerate(top):
            if not isinstance(x, dict):
                continue
            if str(x.get("source_key") or x.get("item_id") or "") == own_key:
                rank = i + 1
                break
        judged = float(r.get("judged_score") or 0)
        try:
            best = float(r.get("own_best_score")) if r.get("own_best_score") not in (None, "") else judged
        except Exception:
            best = judged
        gap12 = scores[0] - scores[1] if len(scores) >= 2 else 0.0
        gap15 = scores[0] - scores[-1] if len(scores) >= 2 else 0.0
        feats.append({
            "judged_score": judged,
            "own_best_score": best,
            "score_minus_best": judged - best,
            "gap12": gap12,
            "gap15": gap15,
            "near_n": float(r.get("own_near_n") or 0) if r.get("own_near_n") not in (None, "") else 0.0,
            "rank_judged": float(rank or 0),
            "is_top1": 1.0 if rank == 1 else 0.0,
        })
    X = pd.DataFrame(feats, index=d.index).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    y = (d.verdict == "same").astype(int).to_numpy()
    g = (d.source_type.astype(str) + ":" + d.source_key.astype(str)).to_numpy()
    return X, y, g


def score_at_threshold(y, p, thr):
    pred = (p >= thr).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    return {"threshold": float(thr), "accuracy": float(accuracy_score(y, pred)),
            "precision": float(pr), "recall": float(rc), "f1": float(f1)}


def best_threshold(y, p):
    best = None
    for thr in np.linspace(0.05, 0.95, 181):
        m = score_at_threshold(y, p, thr)
        if best is None or m["f1"] > best["f1"]:
            best = m
    return best


def main():
    d = load_data()
    X, y, g = build_features(d)
    print(f"rows={len(d)} unique_groups={len(set(g))} same={int(y.sum())} diff={int((1-y).sum())}")
    report = {"status": "COMPETITOR_OWN_RANKER_V1", "rows": int(len(d)), "unique_groups": int(len(set(g))),
              "same": int(y.sum()), "diff": int((1-y).sum()), "features": list(X.columns)}

    # split by market/source_key to avoid leakage
    sss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    tr, va = next(sss.split(X, y, groups=g))
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    model.fit(X.iloc[tr], y[tr])
    pv = model.predict_proba(X.iloc[va])[:, 1]
    base_v = X.iloc[va]["judged_score"].to_numpy()
    report["holdout_auc"] = {"baseline_judged_score": float(roc_auc_score(y[va], base_v)),
                             "trained_ranker": float(roc_auc_score(y[va], pv))}
    report["baseline_best"] = best_threshold(y[va], base_v)
    report["trained_best"] = best_threshold(y[va], pv)
    report["trained_precision_0_85"] = next((score_at_threshold(y[va], pv, t) for t in np.linspace(0.05,0.95,181)
                                             if score_at_threshold(y[va], pv, t)["precision"] >= 0.85), None)

    # grouped cross-validation for stability
    cv = GroupKFold(n_splits=5)
    oof = cross_val_predict(model, X, y, groups=g, cv=cv, method="predict_proba")[:, 1]
    report["cv_auc_trained"] = float(roc_auc_score(y, oof))
    report["cv_best"] = best_threshold(y, oof)

    with open(OUT / "ranker.pkl", "wb") as f:
        pickle.dump({"model": model, "features": list(X.columns),
                     "threshold": report["trained_best"]["threshold"]}, f)
    out_d = d.copy()
    for col in X.columns:
        out_d[col] = X[col].to_numpy()
    out_d["split"] = np.where(np.isin(np.arange(len(d)), va), "val", "train")
    out_d["y"] = y
    out_d.to_csv(OUT / "dataset.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"y": y, "oof_pred": oof, "group": g}).to_csv(OUT / "oof_predictions.csv", index=False, encoding="utf-8-sig")
    (OUT / "train_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
