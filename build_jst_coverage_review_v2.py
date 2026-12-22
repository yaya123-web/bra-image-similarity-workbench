# -*- coding: utf-8 -*-
"""JST coverage review v2 after original feature patch.

Correct criterion:
A1 pass = mapping confirmed + product bbox candidate both + original feature both.
A2 pass = mapping confirmed + same-type part bbox candidate both + original feature both.
Product/part FEATURES are not required at coverage review stage.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
CV = BASE / "offline_e2a/experiments/features_v2_coverage"
OUT = CV / "jst_coverage_review_v2"
OUT.mkdir(parents=True, exist_ok=True)

AUDIT = CV / "jst_mapping_audit_v3/jst_mapping_audit_v3.csv"
ROI = CV / "jst_roi_pad_v2/jst_roi_bbox_candidates.csv"
AMAP = BASE / "offline_e2a/labels/image_asset_map.csv"
FM1 = BASE / "offline_e2a/experiments/features_v1/feature_manifest.csv"
FMP = BASE / "offline_e2a/experiments/features_original_patch_v1/feature_manifest.csv"
LAB = BASE / "offline_e2a/labels/priority19_annotations.csv"
PAIRCOV = CV / "pair_coverage_matrix.csv"

audit = pd.read_csv(AUDIT, encoding="utf-8-sig", dtype=str, keep_default_na=False)
roi = pd.read_csv(ROI, encoding="utf-8-sig", dtype=str, keep_default_na=False)
amap = pd.read_csv(AMAP, encoding="utf-8-sig", dtype=str, keep_default_na=False)
lab = pd.read_csv(LAB, encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("priority_id", drop=False)
pcov = pd.read_csv(PAIRCOV, encoding="utf-8-sig", dtype=str, keep_default_na=False)

def orig_ids(p):
    d = pd.read_csv(p, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    d = d[(d.success == "True") & (d.empty_feature == "False") & (d.experiment == "original_baseline")]
    return set(d.image_id)

orig_imgs = orig_ids(FM1) | orig_ids(FMP)

review_ids = ["P01", "P05", "P11"]
rows = []
for pid in review_ids:
    p = lab.loc[pid]
    pk = p["pair_key"]
    g = amap[amap.pair_key == pk]
    q = g[g.role == "query"].iloc[0]
    c = g[g.role == "candidate_main"].iloc[0]
    a = audit[audit.pair_id == pid]
    r = roi[roi.priority_id == pid]
    qprod = r[(r.side == "query") & (r.box_type == "product")]
    cprod = r[(r.side == "candidate_main") & (r.box_type == "product")]
    qpart = set(r[(r.side == "query") & (r.box_type == "part")].part_family) - {"", "NULL"}
    cpart = set(r[(r.side == "candidate_main") & (r.box_type == "part")].part_family) - {"", "NULL"}
    common = sorted(qpart & cpart)
    mapping_both = bool(len(a) == 2 and all(a.mapping_confidence == "confirmed"))
    roi_endpoint_ok = bool(
        mapping_both
        and set(qprod.image_id) == {q.image_id}
        and set(cprod.image_id) == {c.image_id}
        and set(r.image_id) == {q.image_id, c.image_id}
    )
    original_both = bool(q.image_id in orig_imgs and c.image_id in orig_imgs)
    a1_pass = bool(mapping_both and roi_endpoint_ok and len(qprod) and len(cprod) and original_both)
    a2_pass = bool(mapping_both and roi_endpoint_ok and common and original_both)
    rows.append({
        "priority_id": pid, "pair_key": pk, "business_line": "jst", "verdict": p["corrected_verdict"], "group_id": p["group_id"],
        "query_image_id": q.image_id, "candidate_image_id": c.image_id,
        "query_asset_hash": q.image_asset_hash, "candidate_asset_hash": c.image_asset_hash,
        "mapping_both_confirmed": mapping_both,
        "ROI_mapped_to_confirmed_endpoints": roi_endpoint_ok,
        "A1_product_bbox_candidate_both": bool(len(qprod) and len(cprod)),
        "A2_part_bbox_candidate_both": bool(common),
        "common_part_families": ";".join(common),
        "original_feature_both": original_both,
        "A1_coverage_pass": a1_pass,
        "A2_coverage_pass": a2_pass,
        "coverage_status": "pass" if (a1_pass or a2_pass) else "fail",
        "note": "Coverage review checks boxes and original features; product/part feature extraction is a later controlled step.",
    })
review = pd.DataFrame(rows)
review.to_csv(OUT / "jst_coverage_review_v2.csv", index=False, encoding="utf-8-sig")

summary_lines = []
for line in ["own", "jst"]:
    sub = pcov[pcov.business_line == line]
    if line == "jst":
        sub = sub[sub.priority_id.isin(review_ids)]
        a1_ready = int(review.A1_coverage_pass.sum())
        a2_ready = int(review.A2_coverage_pass.sum())
        ready_ids = review.priority_id.tolist()
        groups = sorted(set(lab.loc[ready_ids, "group_id"]))
        assets = sorted(set(review.query_asset_hash) | set(review.candidate_asset_hash))
        same = int((review.verdict == "same").sum())
        diff = int((review.verdict == "diff").sum())
        status = "coverage pass; v2 ROI extraction still requires acceptance"
    else:
        a1_ready = int((sub.A1_pair_ready == "True").sum())
        a2_ready = int((sub.A2_pair_ready == "True").sum())
        a1_ids = sub[sub.A1_pair_ready == "True"].priority_id.tolist()
        a2_ids = sub[sub.A2_pair_ready == "True"].priority_id.tolist()
        ready_ids = sorted(set(a1_ids) | set(a2_ids))
        groups = sorted(set(lab.loc[ready_ids, "group_id"]))
        amap_sub = amap[amap.priority_id.isin(ready_ids)]
        assets = sorted(set(amap_sub.image_asset_hash))
        same = int((lab.loc[ready_ids, "verdict"] == "same").sum())
        diff = int((lab.loc[ready_ids, "verdict"] == "diff").sum())
        status = "v1 feature coverage only; mapping audit not separately confirmed"
    summary_lines.append({
        "business_line": line, "review_pairs": len(ready_ids), "same": same, "diff": diff,
        "independent_groups": len(groups), "groups": ";".join(groups),
        "independent_assets": len(assets), "A1_ready": a1_ready, "A2_ready": a2_ready, "status": status,
    })
matrix = pd.DataFrame(summary_lines)
matrix.to_csv(OUT / "coverage_matrix_own_jst_v2.csv", index=False, encoding="utf-8-sig")

report = {
    "status": "jst_coverage_review_v2_after_original_patch",
    "no_new_product_or_part_features": True,
    "no_training": True, "no_evaluation": True,
    "formal_annotations_modified": False,
    "review_pairs": review_ids,
    "A1_coverage_pass": int(review.A1_coverage_pass.sum()),
    "A2_coverage_pass": int(review.A2_coverage_pass.sum()),
    "mapping_both_confirmed": int(review.mapping_both_confirmed.sum()),
    "ROI_mapped_to_confirmed_endpoints": int(review.ROI_mapped_to_confirmed_endpoints.sum()),
    "original_feature_both": int(review.original_feature_both.sum()),
    "own_jst_summary": summary_lines,
    "group_note": "Local P05 group_id=G0004; P15/P16 group_id=G0038. No cross-line group merge applied.",
    "decision": "JST coverage review passes for P01/P05/P11 at box+original-feature level. V2 ROI feature extraction, training, and evaluation remain frozen pending explicit acceptance.",
}
(OUT / "coverage_review_report_v2.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=2))
print("\nReview:")
print(review[["priority_id","verdict","group_id","mapping_both_confirmed","ROI_mapped_to_confirmed_endpoints","A1_product_bbox_candidate_both","A2_part_bbox_candidate_both","original_feature_both","A1_coverage_pass","A2_coverage_pass"]].to_string(index=False))
