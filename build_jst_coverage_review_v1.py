# -*- coding: utf-8 -*-
"""JST coverage review v1. No feature extraction, no training, no evaluation."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
CV = BASE / "offline_e2a/experiments/features_v2_coverage"
OUT = CV / "jst_coverage_review_v1"
OUT.mkdir(parents=True, exist_ok=True)

AUDIT = CV / "jst_mapping_audit_v3/jst_mapping_audit_v3.csv"
COV3 = CV / "jst_mapping_audit_v3/jst_roi_coverage_matrix_v3.csv"
ROI = CV / "jst_roi_pad_v2/jst_roi_bbox_candidates.csv"
AMAP = BASE / "offline_e2a/labels/image_asset_map.csv"
FM = BASE / "offline_e2a/experiments/features_v1/feature_manifest.csv"
LAB = BASE / "offline_e2a/labels/priority19_annotations.csv"
PAIRCOV = CV / "pair_coverage_matrix.csv"

audit = pd.read_csv(AUDIT, encoding="utf-8-sig", dtype=str, keep_default_na=False)
cov3 = pd.read_csv(COV3, encoding="utf-8-sig", dtype=str, keep_default_na=False)
roi = pd.read_csv(ROI, encoding="utf-8-sig", dtype=str, keep_default_na=False)
amap = pd.read_csv(AMAP, encoding="utf-8-sig", dtype=str, keep_default_na=False)
fm = pd.read_csv(FM, encoding="utf-8-sig", dtype=str, keep_default_na=False)
lab = pd.read_csv(LAB, encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("priority_id", drop=False)
pcov = pd.read_csv(PAIRCOV, encoding="utf-8-sig", dtype=str, keep_default_na=False)

valid = fm[(fm.success == "True") & (fm.empty_feature == "False")]
orig_imgs = set(valid[valid.experiment == "original_baseline"].image_id)
prod_imgs = set(valid[valid.experiment == "product_roi"].image_id)
part_imgs = set(valid[valid.experiment == "part_roi"].image_id)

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
    product_feature_both = bool(q.image_id in prod_imgs and c.image_id in prod_imgs)
    part_feature_both = bool(q.image_id in part_imgs and c.image_id in part_imgs)
    a1_pass = bool(mapping_both and roi_endpoint_ok and len(qprod) and len(cprod) and original_both and product_feature_both)
    a2_pass = bool(mapping_both and roi_endpoint_ok and common and original_both and part_feature_both)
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
        "product_feature_both": product_feature_both,
        "part_feature_both": part_feature_both,
        "A1_coverage_pass": a1_pass,
        "A2_coverage_pass": a2_pass,
        "coverage_status": "pass" if (a1_pass or a2_pass) else "fail_missing_original_features",
        "review_note": "ROI candidates map to confirmed endpoints, but original/product/part features are not present for these JST endpoints in features_v1.",
    })
review = pd.DataFrame(rows)
review.to_csv(OUT / "jst_coverage_review_v1.csv", index=False, encoding="utf-8-sig")

# Own/JST separated coverage matrix, current state after review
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
        candidate_status = "mapping confirmed; coverage failed: missing original features"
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
        candidate_status = "v1 feature coverage only; mapping audit not separately confirmed"
    summary_lines.append({
        "business_line": line,
        "review_pairs": len(ready_ids), "same": same, "diff": diff,
        "independent_groups": len(groups), "groups": ";".join(groups),
        "independent_assets": len(assets),
        "A1_ready": a1_ready, "A2_ready": a2_ready,
        "status": candidate_status,
    })
matrix = pd.DataFrame(summary_lines)
matrix.to_csv(OUT / "coverage_matrix_own_jst_v1.csv", index=False, encoding="utf-8-sig")

report = {
    "status": "jst_coverage_review_v1_no_extraction_no_evaluation",
    "no_feature_extraction": True, "no_training": True, "no_evaluation": True,
    "formal_annotations_modified": False,
    "review_pairs": review_ids,
    "A1_coverage_pass": int(review.A1_coverage_pass.sum()),
    "A2_coverage_pass": int(review.A2_coverage_pass.sum()),
    "all_fail_reason": "original_feature_both=false for P01/P05/P11",
    "mapping_both_confirmed": int(review.mapping_both_confirmed.sum()),
    "ROI_mapped_to_confirmed_endpoints": int(review.ROI_mapped_to_confirmed_endpoints.sum()),
    "own_jst_summary": summary_lines,
    "group_note": "Local priority19_annotations shows P05 group_id=G0004 and P15/P16 group_id=G0038. The GPT note about P05 sharing G0038 could not be confirmed locally; no cross-line group merge was applied.",
    "decision": "JST coverage review failed due missing original features. v2 extraction, training, and evaluation remain frozen.",
}
(OUT / "coverage_review_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=2))
print("\nReview:")
print(review[["priority_id", "verdict", "group_id", "mapping_both_confirmed", "ROI_mapped_to_confirmed_endpoints", "A1_product_bbox_candidate_both", "A2_part_bbox_candidate_both", "original_feature_both", "A1_coverage_pass", "A2_coverage_pass", "coverage_status"]].to_string(index=False))
