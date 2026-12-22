# -*- coding: utf-8 -*-
"""Extract ROI features for accepted clean G0002 candidate instances."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import extract_e2a_features as ef

BASE = Path(__file__).resolve().parent
SRC = BASE / "offline_e2a/experiments/features_v2_coverage/g0002_roi_annotations_v1/roi_candidates_v1"
PAIR = BASE / "offline_e2a/experiments/features_v2_coverage/g0002_roi_annotations_v1/pair_endpoint_coverage.csv"
OUT = BASE / "offline_e2a/experiments/features_v2_g0002_roi_clean_v1"
(OUT / "crops").mkdir(parents=True, exist_ok=True)


def parse(v): return [int(round(float(x))) for x in str(v).split(",")]


def main():
    roi = pd.read_csv(SRC / "roi_candidates.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    rev = pd.read_csv(SRC / "asset_review.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    clean = set(rev[rev.clean_roi.astype(str).str.lower() == "true"].tile_index)
    roi = roi[roi.tile_index.isin(clean)].copy()
    roi = roi[roi.box_type.isin(["product", "part"])].copy()
    rows = []
    for _, r in roi.iterrows():
        im = Image.open(BASE / r.source_image.replace("\\", "/")).convert("RGB")
        W, H = im.size; p = parse(r.bbox_norm_0_1000)
        crop = im.crop((int(W*p[0]/1000), int(H*p[1]/1000), int(W*p[2]/1000), int(H*p[3]/1000)))
        name = f"G0002_T{int(r.tile_index):02d}_{r.box_type}_{r.box_name}.jpg"
        cp = OUT / "crops" / name
        crop.save(cp, quality=92)
        rows.append({"feature_id": f"G0002_ROI__{int(r.tile_index):02d}__{r.box_type}__{r.box_name}",
                     "experiment": "A1_product_roi" if r.box_type == "product" else "A2_part_roi",
                     "tile_index": r.tile_index, "image_id": r.image_id, "content_hash": r.content_hash,
                     "side": r.side, "verdict": r.verdict, "style_group": r.style_group,
                     "color_instance_id": r.color_instance_id, "box_type": r.box_type, "box_name": r.box_name,
                     "bbox_norm_0_1000": r.bbox_norm_0_1000, "crop_path": str(cp.relative_to(BASE)).replace("\\", "/"),
                     "width": cp.width if False else crop.width, "height": crop.height})
    m = pd.DataFrame(rows)
    torch, model = ef.load_model()
    feats = np.zeros((len(m), ef.DIM), dtype=np.float32); ok = np.zeros(len(m), dtype=bool)
    for s in range(0, len(m), 4):
        ch = m.iloc[s:s+4]
        arr = ef.encode_batch(torch, model, [str(BASE / x) for x in ch.crop_path])
        feats[s:s+len(ch)] = arr; ok[s:s+len(ch)] = True
        print(f"encoded {int(ok.sum())}/{len(m)}", flush=True)
    np.save(OUT / "features.npy", feats); np.save(OUT / "feature_ok.npy", ok)
    m["success"] = ok
    m["feature_norm"] = np.linalg.norm(feats, axis=1)
    m["empty_feature"] = (~ok) | (m.feature_norm < 0.5)
    m.to_csv(OUT / "feature_manifest.csv", index=False, encoding="utf-8-sig")

    # pair-level ROI similarity for pairs with both endpoints accepted clean
    pc = pd.read_csv(PAIR, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    pc = pc[(pc.q_usable.astype(str).str.lower() == "true") & (pc.c_usable.astype(str).str.lower() == "true")].copy()
    by = {(str(r.tile_index), r.box_name): feats[i] for i, r in m.iterrows()}
    sim = []
    for _, r in pc.iterrows():
        for box in ["product", "cup", "neckline", "strap", "underband"]:
            vq = by.get((str(r.q_tile), box)); vc = by.get((str(r.c_tile), box))
            if vq is None or vc is None: continue
            sim.append({"pair_key": r.pair_key, "verdict": r.verdict, "q_tile": r.q_tile, "c_tile": r.c_tile,
                        "box_name": box, "cos": float(np.dot(vq, vc) / ((np.linalg.norm(vq) + 1e-9) * (np.linalg.norm(vc) + 1e-9)))})
    sd = pd.DataFrame(sim); sd.to_csv(OUT / "pair_roi_similarity.csv", index=False, encoding="utf-8-sig")
    report = {"status": "G0002_CLEAN_ROI_FEATURES_EXTRACTED", "tiles": int(len(clean)), "rows": int(len(m)),
              "pairs_both_endpoint_usable": int(pc.pair_key.nunique()),
              "boxes": m.box_name.value_counts().to_dict(),
              "mean_cos_by_box_verdict": sd.groupby(['box_name','verdict'])['cos'].mean().round(4).to_dict(),
              "note": "Auxiliary ROI sample only; not main-ready; labels are G0002 same/diff mapping."}
    (OUT / "roi_expansion_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
