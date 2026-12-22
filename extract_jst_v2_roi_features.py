# -*- coding: utf-8 -*-
"""Extract JST v2 ROI features for P01/P05/P11 only.

No own-line extraction. No training/evaluation. No overwrite of v1/v2 outputs.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

BASE = Path(__file__).resolve().parent
OUT = BASE / "offline_e2a/experiments/features_v2_jst_roi_p01_p05_p11"
(OUT / "crops").mkdir(parents=True, exist_ok=True)
PAIR_IDS = ["P01", "P05", "P11"]
ROI = BASE / "offline_e2a/experiments/features_v2_coverage/jst_roi_pad_v2/jst_roi_bbox_candidates.csv"
UNIQ = pd.read_csv(BASE / "offline_e2a/labels/unique_image_assets.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("image_id", drop=False).to_dict(orient="index")
LAB = pd.read_csv(BASE / "offline_e2a/labels/priority19_annotations.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("priority_id", drop=False)
AUDIT = pd.read_csv(BASE / "offline_e2a/experiments/features_v2_coverage/jst_mapping_audit_v3/jst_mapping_audit_v3.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)

import extract_e2a_features as ef

def parse(v):
    return [int(round(float(x))) for x in str(v).split(",")]

def main():
    roi = pd.read_csv(ROI, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    roi = roi[roi.priority_id.isin(PAIR_IDS)].copy()
    # only product or same-type part families cup/neckline/strap/underband
    roi = roi[(roi.box_type == "product") | roi.part_family.isin(["cup", "neckline", "strap", "underband"])].copy()
    audit_map = {(r.pair_id, r.endpoint_role): r for _, r in AUDIT.iterrows()}
    rows = []
    for _, r in roi.iterrows():
        iid = r["image_id"]
        u = UNIQ[iid]
        p = LAB.loc[r["priority_id"]]
        a = audit_map.get((r["priority_id"], r["side"]))
        box = parse(r["bbox_norm_0_1000"])
        im = Image.open(u["original_path"]).convert("RGB")
        W, H = im.size
        crop = im.crop((int(W*box[0]/1000), int(H*box[1]/1000), int(W*box[2]/1000), int(H*box[3]/1000)))
        crop_name = f"{r['priority_id']}_{r['side']}_{r['box_type']}_{r['box_name']}".replace("/", "_").replace(" ", "_") + ".jpg"
        crop_path = OUT / "crops" / crop_name
        crop.save(crop_path, quality=92)
        experiment = "A1_product_roi" if r.box_type == "product" else "A2_part_roi"
        rows.append({
            "feature_id": f"JST_V2__{experiment}__{r['priority_id']}__{r['side']}__{r['box_name']}",
            "experiment": experiment,
            "priority_id": r["priority_id"],
            "pair_key": p["pair_key"],
            "side": r["side"],
            "image_id": iid,
            "asset_hash": u["image_asset_hash"],
            "box_type": r["box_type"],
            "box_name": r["box_name"],
            "part_family": r["part_family"],
            "business_line": "jst",
            "verdict": p["corrected_verdict"],
            "group_id": p["group_id"],
            "source": p["market_source_type"],
            "mapping_confidence": a.mapping_confidence if a is not None else "unknown",
            "mapping_audit_verdict": a.mapping_audit_verdict if a is not None else "NULL",
            "bbox_norm_0_1000": r["bbox_norm_0_1000"],
            "bbox_version": "qa_package_v3_candidates",
            "crop_path": str(crop_path.relative_to(BASE)).replace("\\", "/"),
            "width": crop.width,
            "height": crop.height,
        })
    m = pd.DataFrame(rows)
    m.to_csv(OUT / "feature_manifest.csv", index=False, encoding="utf-8-sig")
    m.to_csv(OUT / "A1_A2_manifest.csv", index=False, encoding="utf-8-sig")

    torch, model = ef.load_model()
    feats = np.zeros((len(m), ef.DIM), dtype=np.float32)
    ok = np.zeros(len(m), dtype=bool)
    for s in range(0, len(m), 4):
        ch = m.iloc[s:s+4]
        arr = ef.encode_batch(torch, model, list(ch.crop_path))
        feats[s:s+len(ch)] = arr
        ok[s:s+len(ch)] = True
        print(f"encoded {int(ok.sum())}/{len(m)}", flush=True)
    np.save(OUT / "features.npy", feats)
    np.save(OUT / "feature_ok.npy", ok)
    m["success"] = ok
    m["feature_norm"] = np.linalg.norm(feats, axis=1)
    m["empty_feature"] = (~ok) | (m.feature_norm < 0.5)
    m.to_csv(OUT / "feature_manifest.csv", index=False, encoding="utf-8-sig")
    m.to_csv(OUT / "A1_A2_manifest.csv", index=False, encoding="utf-8-sig")

    def stat(exp):
        d = m[m.experiment == exp]
        return {
            "rows": int(len(d)), "success": int(d.success.sum()), "failure": int((~d.success).sum()),
            "empty_features": int(d.empty_feature.sum()),
            "pairs": sorted(d.priority_id.unique().tolist()),
            "endpoints": sorted(d.image_id.unique().tolist()),
            "groups": sorted(d.group_id.unique().tolist()),
            "verdicts": d.verdict.value_counts().astype(int).to_dict(),
        }
    asset_counts = m.groupby("asset_hash").size()
    report = {
        "status": "jst_v2_roi_features_complete_pending_integrity_acceptance",
        "scope": {"pairs": PAIR_IDS, "own_line": False, "stress_audit_lowres": False},
        "no_training": True, "no_evaluation": True, "no_threshold_change": True,
        "formal_annotations_modified": False, "online_modified": False,
        "A1_product_roi": stat("A1_product_roi"),
        "A2_part_roi": stat("A2_part_roi"),
        "repeated_asset_count": int((asset_counts > 1).sum()),
        "repeated_asset_max_rows": int(asset_counts.max()),
        "mapping_confidence_counts": m.mapping_confidence.value_counts().to_dict(),
        "decision": "Feature extraction only. Training and effect evaluation remain frozen.",
    }
    (OUT / "feature_extraction_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
