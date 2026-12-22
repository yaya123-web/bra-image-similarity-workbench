# -*- coding: utf-8 -*-
"""Descriptive pair-level probe for E2-A ROI features.

No training, no AUC/Recall/FPR evaluation, no threshold tuning.
Only checks which pairs have endpoint features and computes descriptive cosine scores.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
FDIR = BASE / "offline_e2a/experiments/features_v1"
AMAP = BASE / "offline_e2a/labels/image_asset_map.csv"
PRIORITY = BASE / "offline_e2a/labels/priority19_annotations.csv"

manifest = pd.read_csv(FDIR / "feature_manifest.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
feats = np.load(FDIR / "features.npy")
ok = np.load(FDIR / "feature_ok.npy").astype(bool)
amap = pd.read_csv(AMAP, encoding="utf-8-sig", dtype=str, keep_default_na=False)
pr = pd.read_csv(PRIORITY, encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("pair_key", drop=False)

valid = manifest[(manifest["success"] == "True") & (manifest["empty_feature"] == "False")].copy()
vec = {}
for i, r in valid.iterrows():
    vec[r["feature_id"]] = feats[int(r.name)] if int(r.name) < len(feats) else feats[i]

def fid(exp, iid, name=""):
    if exp == "original_baseline":
        return f"original_baseline__{iid}"
    if exp == "product_roi":
        return f"product_roi__{iid}__{name}"
    return f"part_roi__{iid}__{name}"

def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

def feature_ids(exp, iid):
    if exp == "original_baseline":
        x = [fid(exp, iid)]
        return [v for v in x if v in vec]
    pre = f"{exp}__{iid}__"
    return [k for k in vec if k.startswith(pre)]

rows = []
for pk, g in amap.groupby("pair_key"):
    q = g[g.role == "query"]["image_id"].tolist()
    c = g[g.role == "candidate_main"]["image_id"].tolist()
    if not q or not c:
        continue
    qi, ci = q[0], c[0]
    p = pr.loc[pk]
    row = {
        "pair_key": pk, "priority_id": p["priority_id"], "verdict": p["corrected_verdict"],
        "business_line": p["business_line"], "group_id": p["group_id"], "source": p["market_source_type"],
        "query_image_id": qi, "candidate_image_id": ci,
    }
    # original
    qf, cf = feature_ids("original_baseline", qi), feature_ids("original_baseline", ci)
    row["original_available"] = bool(qf and cf)
    row["score_original"] = cos(vec[qf[0]], vec[cf[0]]) if qf and cf else ""
    # product ROI: max over product boxes per endpoint
    qf, cf = feature_ids("product_roi", qi), feature_ids("product_roi", ci)
    row["product_available"] = bool(qf and cf)
    row["product_roi_count"] = len(qf) * len(cf) if qf and cf else 0
    row["score_product_roi_max"] = max((cos(vec[a], vec[b]) for a in qf for b in cf), default="")
    # part ROI: match parts by box name when possible, otherwise max over all common-name parts
    qf, cf = feature_ids("part_roi", qi), feature_ids("part_roi", ci)
    qnames = {k.split("__")[-1]: k for k in qf}
    cnames = {k.split("__")[-1]: k for k in cf}
    common = sorted(set(qnames) & set(cnames))
    row["part_available"] = bool(common)
    row["part_common_names"] = ";".join(common)
    row["score_part_roi_max"] = max((cos(vec[qnames[n]], vec[cnames[n]]) for n in common), default="")
    row["score_part_roi_mean"] = float(np.mean([cos(vec[qnames[n]], vec[cnames[n]]) for n in common])) if common else ""
    rows.append(row)

df = pd.DataFrame(rows)
df.to_csv(FDIR / "pair_probe_scores.csv", index=False, encoding="utf-8-sig")

report = {
    "status": "descriptive_probe_only_no_training_no_evaluation",
    "pairs_total": int(len(df)),
    "original_available_pairs": int(df.original_available.sum()),
    "product_available_pairs": int(df.product_available.sum()),
    "part_available_pairs": int(df.part_available.sum()),
    "all_three_available_pairs": int((df.original_available & df.product_available & df.part_available).sum()),
    "coverage_by_line": df.groupby("business_line")[["original_available", "product_available", "part_available"]].sum().astype(int).to_dict(),
    "covered_pairs": df[df.original_available | df.product_available | df.part_available][
        ["priority_id", "verdict", "business_line", "group_id", "source", "original_available", "product_available", "part_available"]
    ].to_dict(orient="records"),
    "decision": "Do not start large-scale training. Coverage is too small for stable training or effect evaluation.",
}
(FDIR / "pair_probe_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=2))
print("\nscores")
print(df[df.original_available | df.product_available | df.part_available][
    ["priority_id", "verdict", "business_line", "score_original", "score_product_roi_max", "score_part_roi_max", "product_roi_count", "part_common_names"]
].to_string(index=False))
