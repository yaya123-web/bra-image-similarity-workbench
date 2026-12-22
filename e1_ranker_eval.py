#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E1 grouped evaluation: does DINOv3 patch correspondence add value beyond v4 global score?

Inputs:
  * E0 pair_features_v4.csv
  * E1 patch_pair_features.csv from e1_patch_features.py

Primary models, fit separately by business line:
  baseline: current v4 business score only (raw score; threshold calibrated in outer-train groups)
  E1: L2 logistic regression over [baseline score + DINOv3 patch correspondence features]

Evaluation:
  * repeated 3-fold StratifiedGroupKFold (default 5 repeats)
  * inner grouped OOF probabilities calibrate E1 threshold to target FPR
  * baseline threshold is calibrated using outer-train groups only
  * group bootstrap is paired across baseline and E1 predictions
  * reports legacy version / market source / run_id strata

No database connection, no index mutation, no image downloads.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PATCH_FEATURES = [
    "patch_q2d_maxsim_mean",
    "patch_d2q_maxsim_mean",
    "patch_maxsim_symmetric_min",
    "patch_q2d_top20_mean",
    "patch_d2q_top20_mean",
    "patch_mutual_ratio",
    "patch_mutual_sim_mean",
    "patch_mutual_grid_coverage_4x4",
    "patch_mutual_displacement_mad",
    "patch_affine_inlier_ratio",
]


def safe_auc(y, s):
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    ok = np.isfinite(s)
    if ok.sum() == 0 or len(np.unique(y[ok])) < 2:
        return float("nan")
    return float(roc_auc_score(y[ok], s[ok]))


def threshold_for_fpr(y, score, target_fpr):
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    neg = score[(y == 0) & np.isfinite(score)]
    if len(neg) == 0:
        return float("inf")
    # Candidate thresholds from observed negative scores; smallest threshold
    # satisfying empirical train-side FPR maximizes train-side recall.
    candidates = np.r_[np.unique(neg), np.inf]
    valid = [t for t in candidates if np.mean(neg >= t) <= target_fpr + 1e-12]
    return float(min(valid)) if valid else float("inf")


def metric_pack(y, score, pred):
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    pred = np.asarray(pred, dtype=bool)
    pos, neg = y == 1, y == 0
    return {
        "n": int(len(y)), "same": int(pos.sum()), "diff": int(neg.sum()),
        "auc": safe_auc(y, score),
        "recall": float(pred[pos].mean()) if pos.any() else float("nan"),
        "fpr": float(pred[neg].mean()) if neg.any() else float("nan"),
    }


def class_group_counts(y, groups):
    y = np.asarray(y, dtype=int)
    groups = np.asarray(groups, dtype=str)
    return {str(c): int(len(np.unique(groups[y == c]))) for c in (0, 1)}


def make_model(C=0.3):
    # Small, regularized model to avoid spending the limited group count on a
    # high-capacity ranker. Batch/source metadata are intentionally excluded.
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
        ("lr", LogisticRegression(C=C, class_weight=None, max_iter=3000, solver="lbfgs")),
    ])


def inner_oof_prob(X, y, groups, seed, max_splits=3, C=0.3):
    counts = class_group_counts(y, groups)
    n_splits = min(max_splits, counts["0"], counts["1"])
    if n_splits < 2:
        raise RuntimeError(f"not enough class-bearing groups for inner calibration: {counts}")
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.full(len(y), np.nan, dtype=float)
    fold_diag = []
    for fold, (tr, va) in enumerate(splitter.split(X, y, groups), 1):
        if len(np.unique(y[tr])) < 2:
            raise RuntimeError("inner training fold has only one class")
        model = make_model(C)
        model.fit(X[tr], y[tr])
        oof[va] = model.predict_proba(X[va])[:, 1]
        overlap = set(groups[tr]) & set(groups[va])
        if overlap:
            raise RuntimeError("group leakage in inner split")
        fold_diag.append({
            "fold": fold, "train_rows": int(len(tr)), "valid_rows": int(len(va)),
            "train_groups": int(len(set(groups[tr]))), "valid_groups": int(len(set(groups[va]))),
            "valid_same_groups": class_group_counts(y[va], groups[va])["1"],
            "valid_diff_groups": class_group_counts(y[va], groups[va])["0"],
        })
    if not np.isfinite(oof).all():
        raise RuntimeError("inner OOF has missing predictions")
    return oof, fold_diag


def summarize_repeats(repeat_rows, target_fpr):
    # repeat_rows: list of per-repeat dicts containing arrays for each model.
    result = {}
    for model_name in ("baseline", "e1"):
        packs = []
        for rr in repeat_rows:
            packs.append(metric_pack(rr["y"], rr[f"{model_name}_score"], rr[f"{model_name}_pred"]))
        result[model_name] = {
            "mean": {k: float(np.nanmean([p[k] for p in packs])) for k in ("auc", "recall", "fpr")},
            "std": {k: float(np.nanstd([p[k] for p in packs], ddof=1)) if len(packs) > 1 else 0.0
                    for k in ("auc", "recall", "fpr")},
            "per_repeat": packs,
        }
    result["delta_e1_minus_baseline"] = {
        k: result["e1"]["mean"][k] - result["baseline"]["mean"][k]
        for k in ("auc", "recall", "fpr")
    }
    result["target_fpr"] = target_fpr
    return result


def paired_group_bootstrap(repeat_rows, group_ids, n_boot=2000, seed=20261218):
    rng = np.random.default_rng(seed)
    uniq = np.unique(np.asarray(group_ids, dtype=str))
    group_to_ix = {g: np.where(np.asarray(group_ids, dtype=str) == g)[0] for g in uniq}
    stats = {k: [] for k in ("delta_auc", "delta_recall", "delta_fpr", "baseline_recall", "e1_recall", "baseline_fpr", "e1_fpr")}
    if len(uniq) < 8:
        return {"status": "too_few_groups", "groups": int(len(uniq))}
    for _ in range(n_boot):
        sampled = rng.choice(uniq, size=len(uniq), replace=True)
        ix = np.concatenate([group_to_ix[g] for g in sampled])
        per_repeat = []
        for rr in repeat_rows:
            y = rr["y"][ix]
            if len(np.unique(y)) < 2:
                continue
            b = metric_pack(y, rr["baseline_score"][ix], rr["baseline_pred"][ix])
            e = metric_pack(y, rr["e1_score"][ix], rr["e1_pred"][ix])
            per_repeat.append((b, e))
        if not per_repeat:
            continue
        b_auc = np.nanmean([x[0]["auc"] for x in per_repeat])
        e_auc = np.nanmean([x[1]["auc"] for x in per_repeat])
        b_rec = np.nanmean([x[0]["recall"] for x in per_repeat])
        e_rec = np.nanmean([x[1]["recall"] for x in per_repeat])
        b_fpr = np.nanmean([x[0]["fpr"] for x in per_repeat])
        e_fpr = np.nanmean([x[1]["fpr"] for x in per_repeat])
        vals = {"delta_auc": e_auc - b_auc, "delta_recall": e_rec - b_rec,
                "delta_fpr": e_fpr - b_fpr, "baseline_recall": b_rec, "e1_recall": e_rec,
                "baseline_fpr": b_fpr, "e1_fpr": e_fpr}
        for k, v in vals.items():
            if np.isfinite(v):
                stats[k].append(float(v))
    out = {"status": "ok", "groups": int(len(uniq)), "replicates": int(n_boot)}
    for k, vals in stats.items():
        out[k] = {
            "mean": float(np.mean(vals)) if vals else None,
            "ci95": [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))] if len(vals) >= 50 else None,
        }
    return out


def stratum_report(pred_rows: pd.DataFrame, fields):
    out = {}
    for field in fields:
        if field not in pred_rows.columns:
            continue
        groups_out = {}
        for val, g in pred_rows.groupby(field, dropna=False):
            yy = g["y"].to_numpy(dtype=int)
            baseline_packs, e1_packs = [], []
            for _, r in g.groupby("repeat"):
                if len(r) == 0:
                    continue
                baseline_packs.append(metric_pack(r["y"], r["baseline_score"], r["baseline_pred"]))
                e1_packs.append(metric_pack(r["y"], r["e1_score"], r["e1_pred"]))
            groups_out[str(val)] = {
                "rows": int(g["pair_key"].nunique()), "same": int((yy == 1).sum()), "diff": int((yy == 0).sum()),
                "groups": int(g["group_id"].nunique()),
                "same_groups": int(g.loc[g["y"] == 1, "group_id"].nunique()),
                "diff_groups": int(g.loc[g["y"] == 0, "group_id"].nunique()),
                "baseline_auc_mean": float(np.nanmean([x["auc"] for x in baseline_packs])) if baseline_packs else None,
                "e1_auc_mean": float(np.nanmean([x["auc"] for x in e1_packs])) if e1_packs else None,
                "baseline_recall_mean": float(np.nanmean([x["recall"] for x in baseline_packs])) if baseline_packs else None,
                "e1_recall_mean": float(np.nanmean([x["recall"] for x in e1_packs])) if e1_packs else None,
                "baseline_fpr_mean": float(np.nanmean([x["fpr"] for x in baseline_packs])) if baseline_packs else None,
                "e1_fpr_mean": float(np.nanmean([x["fpr"] for x in e1_packs])) if e1_packs else None,
            }
        out[field] = groups_out
    return out


def run_line(df, line, target_fpr, fixed_threshold, args):
    if line == "own":
        base_col = "v4_struct_score"
    else:
        # Prefer the JST score recomputed using the exact reencode_index.py preprocessing
        # for extra images. Fall back only for older patch-feature exports.
        base_col = ("jst_business_score_e1_reencoded_multi"
                    if "jst_business_score_e1_reencoded_multi" in df.columns
                    else "jst_business_score")
    use = df[(df["business_line"] == line) & df["verdict"].isin(["same", "diff"])].copy()
    use["y"] = (use["verdict"] == "same").astype(int)
    use[base_col] = pd.to_numeric(use[base_col], errors="coerce")
    for c in PATCH_FEATURES:
        use[c] = pd.to_numeric(use[c], errors="coerce")
    required = [base_col, "group_id"] + PATCH_FEATURES
    before = len(use)
    use = use.dropna(subset=[base_col, "group_id"])
    # Patch features with no valid value for a row are retained and imputed inside each train fold.
    # But a fully missing patch vector indicates image extraction failure and is excluded from E1;
    # baseline is evaluated on this same complete-feature intersection for a fair paired comparison.
    patch_valid = use[PATCH_FEATURES].notna().any(axis=1)
    if "patch_preprocess_compat_ok" in use.columns:
        patch_valid &= use["patch_preprocess_compat_ok"].astype(str).str.lower().isin(["true", "1", "yes"])
    use = use[patch_valid].copy()
    if len(use) < 30 or use["y"].nunique() < 2:
        return {"status": "insufficient_rows", "line": line, "rows_before": before, "rows_after": len(use)}

    y = use["y"].to_numpy(dtype=int)
    groups = use["group_id"].astype(str).to_numpy()
    X = use[[base_col] + PATCH_FEATURES].to_numpy(dtype=float)
    base = use[base_col].to_numpy(dtype=float)
    counts = class_group_counts(y, groups)
    outer_n = min(args.folds, counts["0"], counts["1"])
    if outer_n < 2:
        return {"status": "insufficient_class_groups", "line": line, "n": len(use), "class_groups": counts}

    repeat_rows = []
    diag_rows = []
    all_pred_rows = []
    for rep in range(args.repeats):
        splitter = StratifiedGroupKFold(n_splits=outer_n, shuffle=True, random_state=args.seed + rep * 101)
        base_pred = np.zeros(len(use), dtype=bool)
        e1_pred = np.zeros(len(use), dtype=bool)
        e1_score = np.full(len(use), np.nan, dtype=float)
        base_thr_per_row = np.full(len(use), np.nan)
        e1_thr_per_row = np.full(len(use), np.nan)
        test_seen = np.zeros(len(use), dtype=int)

        for fold, (tr, te) in enumerate(splitter.split(X, y, groups), 1):
            if set(groups[tr]) & set(groups[te]):
                raise RuntimeError("group leakage in outer split")
            if len(np.unique(y[tr])) < 2:
                raise RuntimeError(f"outer train has one class: line={line} rep={rep} fold={fold}")

            # Baseline threshold is calibrated using only outer-train groups.
            bthr = threshold_for_fpr(y[tr], base[tr], target_fpr)
            base_pred[te] = base[te] >= bthr
            base_thr_per_row[te] = bthr

            # Nested grouped OOF on outer-train groups calibrates the learned ranker threshold.
            inner_prob, inner_diag = inner_oof_prob(
                X[tr], y[tr], groups[tr], seed=args.seed + rep * 101 + fold * 17,
                max_splits=args.inner_folds, C=args.C
            )
            ethr = threshold_for_fpr(y[tr], inner_prob, target_fpr)
            model = make_model(args.C)
            model.fit(X[tr], y[tr])
            probs = model.predict_proba(X[te])[:, 1]
            e1_score[te] = probs
            e1_pred[te] = probs >= ethr
            e1_thr_per_row[te] = ethr
            test_seen[te] += 1

            test_class_groups = class_group_counts(y[te], groups[te])
            diag_rows.append({
                "repeat": rep + 1, "fold": fold,
                "train_rows": int(len(tr)), "test_rows": int(len(te)),
                "train_groups": int(len(set(groups[tr]))), "test_groups": int(len(set(groups[te]))),
                "test_same_groups": test_class_groups["1"], "test_diff_groups": test_class_groups["0"],
                "baseline_threshold": float(bthr), "e1_probability_threshold": float(ethr),
                "inner_folds": inner_diag,
                "warning": "test fold has fewer than 3 same or diff groups" if min(test_class_groups.values()) < 3 else "",
            })
        if not np.all(test_seen == 1):
            raise RuntimeError("outer repeated OOF did not predict each row exactly once per repeat")
        rr = {"y": y, "baseline_score": base, "baseline_pred": base_pred,
              "e1_score": e1_score, "e1_pred": e1_pred,
              "baseline_threshold": base_thr_per_row, "e1_threshold": e1_thr_per_row}
        repeat_rows.append(rr)
        for i in range(len(use)):
            row = use.iloc[i]
            all_pred_rows.append({
                "pair_key": row["pair_key"], "business_line": line, "repeat": rep + 1,
                "group_id": row["group_id"], "verdict": row["verdict"], "y": int(y[i]),
                "legacy_index_version": row.get("legacy_index_version", ""),
                "market_source_type": row.get("market_source_type", ""),
                "run_id": row.get("run_id", ""), "tag": row.get("tag", ""),
                "baseline_score": float(base[i]), "baseline_pred": bool(base_pred[i]),
                "baseline_threshold": float(base_thr_per_row[i]),
                "e1_score": float(e1_score[i]), "e1_pred": bool(e1_pred[i]),
                "e1_threshold": float(e1_thr_per_row[i]),
            })

    summary = summarize_repeats(repeat_rows, target_fpr)
    bootstrap = paired_group_bootstrap(repeat_rows, groups, n_boot=args.bootstrap, seed=args.seed + (1 if line == "own" else 2))
    pred_df = pd.DataFrame([x for x in all_pred_rows])
    fixed_pred = base >= fixed_threshold
    fixed = metric_pack(y, base, fixed_pred)
    summary.update({
        "status": "ok", "line": line, "baseline_score_field": base_col,
        "rows_before_patch_complete": int(before), "rows_evaluated": int(len(use)),
        "patch_coverage_on_scored_rows": float(len(use) / before) if before else None,
        "same": int((y == 1).sum()), "diff": int((y == 0).sum()),
        "groups": int(len(np.unique(groups))), "class_groups": counts,
        "target_fpr": target_fpr,
        "fixed_online_threshold": fixed_threshold,
        "fixed_online_threshold_on_same_rows": fixed,
        "paired_group_bootstrap_ci95": bootstrap,
        "outer_fold_diagnostics": diag_rows,
        "repeats": args.repeats, "outer_folds": outer_n, "inner_folds_max": args.inner_folds,
        "model": f"StandardScaler + L2 LogisticRegression(C={args.C})",
        "features": [base_col] + PATCH_FEATURES,
        "important_note": "E1 and baseline are compared on the identical rows with complete patch features. Thresholds are calibrated only inside the outer-training groups; no outer-test labels are used.",
    })
    if line == "jst" and "jst_business_score" in use.columns:
        old_score = pd.to_numeric(use["jst_business_score"], errors="coerce").to_numpy(dtype=float)
        old_ok = np.isfinite(old_score)
        if old_ok.any():
            old_y = y[old_ok]
            old_s = old_score[old_ok]
            summary["e0_jst_score_before_exact_preprocess_audit"] = {
                "n": int(old_ok.sum()),
                "auc": safe_auc(old_y, old_s),
                "fixed_0_68": metric_pack(old_y, old_s, old_s >= 0.68),
                "note": "Diagnostic only; primary baseline above uses the score recomputed with exact reencode_index preprocessing for JST extra images.",
            }
    return summary, pred_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e0-features", required=True)
    ap.add_argument("--patch-features", required=True)
    ap.add_argument("--out-dir", default="offline_e1_eval")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--inner-folds", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--C", type=float, default=0.3)
    ap.add_argument("--own-fpr", type=float, default=0.03)
    ap.add_argument("--jst-fpr", type=float, default=0.09)
    args = ap.parse_args()

    e0 = pd.read_csv(args.e0_features, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    patch = pd.read_csv(args.patch_features, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if e0["pair_key"].duplicated().any() or patch["pair_key"].duplicated().any():
        raise SystemExit("pair_key must be unique in E0 and patch feature files")
    df = e0.merge(patch, on="pair_key", how="inner", suffixes=("", "_patch"), validate="one_to_one")
    # Keep authoritative labels and group assignment from E0; detect rather than silently reconcile.
    for col in ("verdict", "business_line", "group_id"):
        alt = f"{col}_patch"
        if alt in df.columns:
            mismatch = (df[col].astype(str) != df[alt].astype(str)).sum()
            if mismatch:
                raise SystemExit(f"{col} mismatch between E0 and patch file: {mismatch}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = {}
    predictions = []
    for line, fpr, thr in (("own", args.own_fpr, 0.77), ("jst", args.jst_fpr, 0.68)):
        result = run_line(df, line, fpr, thr, args)
        if isinstance(result, tuple):
            summary, pred = result
            summaries[line] = summary
            predictions.append(pred)
        else:
            summaries[line] = result

    if predictions:
        pred_df = pd.concat(predictions, ignore_index=True)
        pred_df.to_csv(out_dir / "e1_oof_predictions.csv", index=False, encoding="utf-8-sig")
        strat = {}
        for line in ("own", "jst"):
            sub = pred_df[pred_df["business_line"] == line]
            strat[line] = stratum_report(sub, ["legacy_index_version", "market_source_type", "run_id", "tag"])
        summaries["stratified_oof"] = strat
        # Inspection queue: false negatives and highest-scoring false positives under E1 OOF.
        mean_pred = pred_df.groupby("pair_key").agg(
            verdict=("verdict", "first"), business_line=("business_line", "first"),
            group_id=("group_id", "first"), e1_score=("e1_score", "mean"),
            e1_pred=("e1_pred", "mean"), baseline_score=("baseline_score", "mean"),
            baseline_pred=("baseline_pred", "mean"),
            legacy_index_version=("legacy_index_version", "first"),
            market_source_type=("market_source_type", "first"),
        ).reset_index()
        mean_pred["error_type"] = np.where(
            (mean_pred["verdict"] == "same") & (mean_pred["e1_pred"] < 0.5), "E1_false_negative",
            np.where((mean_pred["verdict"] == "diff") & (mean_pred["e1_pred"] >= 0.5), "E1_false_positive", "")
        )
        inspect = mean_pred[mean_pred["error_type"] != ""].sort_values("e1_score", ascending=False)
        inspect.to_csv(out_dir / "e1_error_review_queue.csv", index=False, encoding="utf-8-sig")

    report = {
        "description": "E1 DINOv3 patch-token correspondence + grouped L2 logistic reranker",
        "model_features_do_not_include": ["HSV color", "LBP texture", "title", "brand", "category", "source identifiers", "batch identifiers"],
        "results": summaries,
        "decision_rule": {
            "continue_candidate": "E1 improves grouped OOF AUC and same-FPR Recall on paired bootstrap; no material FPR increase in structural hard-negative/source strata.",
            "target_business_gain": "Long-term target remains +8 to +10 percentage points Recall at matched FPR; a smaller E1 gain is only an incremental candidate, not final acceptance.",
        },
    }
    (out_dir / "e1_ranker_metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    print(f"Wrote E1 report to {out_dir}")


if __name__ == "__main__":
    main()
