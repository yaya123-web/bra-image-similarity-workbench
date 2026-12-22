# -*- coding: utf-8 -*-
"""Controlled E2-A feature extraction only.

Extracts:
- original_baseline: original image global v4 vector
- product_roi: E2-A1 product ROI crops
- part_roi: E2-A2 main_part_roi crops only

No training, no scoring, no threshold changes, no evaluation.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

BASE = Path(__file__).resolve().parent
PREV = BASE / "offline_e2a/experiments/crop_previews_v1"
OUT = BASE / "offline_e2a/experiments/features_v1"
OUT.mkdir(parents=True, exist_ok=True)
CKPT = BASE / "finetuned_gpu_best_v4.pt"
MODEL_PATH = "C:/Users/HZ/.cache/modelscope/models/facebook--dinov3-vitl16-pretrain-lvd1689m/snapshots/master"
UNIQ = pd.read_csv(BASE / "offline_e2a/labels/unique_image_assets.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
A1 = pd.read_csv(PREV / "E2-A1_product_roi_v1/crop_manifest.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
A2 = pd.read_csv(PREV / "E2-A2_part_roi_v1/crop_manifest.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
ASSET = UNIQ.set_index("image_id", drop=False).to_dict(orient="index")
DIM = 1024
N_REGISTER = 4


def load_model():
    import torch
    from transformers import AutoModel
    torch.set_num_threads(6)
    model = AutoModel.from_pretrained(MODEL_PATH).to("cpu").eval()
    ck = torch.load(CKPT, map_location="cpu")
    state = ck.get("state", ck) if isinstance(ck, dict) else ck
    inc = model.load_state_dict(state, strict=False)
    if inc.missing_keys or inc.unexpected_keys:
        raise RuntimeError(f"checkpoint mismatch missing={len(inc.missing_keys)} unexpected={len(inc.unexpected_keys)}")
    return torch, model


def encode_batch(torch, model, paths):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    ims = []
    for p in paths:
        im = Image.open(p).convert("RGB").resize((224, 224))
        ims.append(torch.from_numpy(np.asarray(im, dtype=np.uint8).copy()).permute(2, 0, 1).float() / 255.0)
    x = torch.stack(ims)
    x = (x - mean) / std
    with torch.no_grad():
        h = model(pixel_values=x).last_hidden_state
        if h.ndim != 3 or h.shape[1] != 1 + N_REGISTER + 196 or h.shape[2] != DIM:
            raise RuntimeError(f"unexpected hidden shape {tuple(h.shape)}")
        p = h[:, 1 + N_REGISTER:, :]
        g = h[:, 0, :] + p.mean(dim=1)
        g = torch.nn.functional.normalize(g, p=2, dim=-1)
    return g.cpu().numpy().astype(np.float32)


def rows():
    out = []
    # original baseline: all unique images used by any approved product/part ROI
    used_ids = sorted(set(A1.image_id) | set(A2[A2.include_in_main_metric == "yes"].image_id))
    for iid in used_ids:
        u = ASSET[iid]
        out.append({
            "feature_id": f"original_baseline__{iid}",
            "experiment": "original_baseline",
            "image_id": iid,
            "asset_hash": u["image_asset_hash"],
            "roi_id": "ORIGINAL",
            "box_type": "original",
            "part_name": "",
            "experiment_group": "original_reference",
            "include_in_main_metric": "reference",
            "bbox_version": "qa_package_v3",
            "source_path": u["original_path"],
            "width": Image.open(u["original_path"]).size[0],
            "height": Image.open(u["original_path"]).size[1],
        })
    for _, r in A1.iterrows():
        out.append({
            "feature_id": f"product_roi__{r['image_id']}__{r['box_name']}",
            "experiment": "product_roi",
            "image_id": r["image_id"],
            "asset_hash": ASSET[r["image_id"]]["image_asset_hash"],
            "roi_id": r["box_name"],
            "box_type": r["box_type"],
            "part_name": "",
            "experiment_group": r["usage_group"],
            "include_in_main_metric": r["include_in_main_metric"],
            "bbox_version": "qa_package_v3",
            "source_path": r["crop_path"],
            "width": Image.open(r["crop_path"]).size[0],
            "height": Image.open(r["crop_path"]).size[1],
        })
    for _, r in A2[A2.include_in_main_metric == "yes"].iterrows():
        out.append({
            "feature_id": f"part_roi__{r['image_id']}__{r['box_name']}",
            "experiment": "part_roi",
            "image_id": r["image_id"],
            "asset_hash": ASSET[r["image_id"]]["image_asset_hash"],
            "roi_id": r["box_name"],
            "box_type": r["box_type"],
            "part_name": r["box_name"],
            "experiment_group": r["usage_group"],
            "include_in_main_metric": r["include_in_main_metric"],
            "bbox_version": "qa_package_v3",
            "source_path": r["crop_path"],
            "width": Image.open(r["crop_path"]).size[0],
            "height": Image.open(r["crop_path"]).size[1],
        })
    return out


def main():
    plan = rows()
    plan_df = pd.DataFrame(plan)
    plan_df.to_csv(OUT / "feature_manifest.csv", index=False, encoding="utf-8-sig")
    torch, model = load_model()
    feats = np.zeros((len(plan_df), DIM), dtype=np.float32)
    ok = np.zeros(len(plan_df), dtype=bool)
    t0 = time.time()
    batch = 4
    for s in range(0, len(plan_df), batch):
        chunk = plan_df.iloc[s:s + batch]
        try:
            arr = encode_batch(torch, model, list(chunk["source_path"]))
            feats[s:s + len(chunk)] = arr
            ok[s:s + len(chunk)] = True
        except Exception as exc:
            print(f"batch {s//batch+1} failed: {exc}")
        print(f"encoded {int(ok.sum())}/{len(plan_df)}; {time.time()-t0:.1f}s", flush=True)
    np.save(OUT / "features.npy", feats)
    np.save(OUT / "feature_ok.npy", ok)
    plan_df["success"] = ok
    plan_df["feature_norm"] = np.linalg.norm(feats, axis=1)
    plan_df["empty_feature"] = (~ok) | (plan_df["feature_norm"] < 0.5) | (~np.isfinite(plan_df["feature_norm"]))
    plan_df.to_csv(OUT / "feature_manifest.csv", index=False, encoding="utf-8-sig")

    sizes = plan_df.groupby("experiment").agg(
        rows=("feature_id", "size"),
        mean_w=("width", "mean"),
        min_w=("width", "min"),
        max_w=("width", "max"),
        mean_h=("height", "mean"),
        min_h=("height", "min"),
        max_h=("height", "max"),
    ).round(2).to_dict(orient="index")
    asset_counts = plan_df.groupby("asset_hash").size()
    report = {
        "status": "controlled_feature_extraction_complete",
        "no_training": True,
        "no_evaluation": True,
        "model": {"checkpoint": CKPT.name, "model_path": MODEL_PATH, "preprocess": "RGB resize 224 + ImageNet mean/std; CLS+mean(patch) normalized"},
        "success_count": int(ok.sum()),
        "failure_count": int((~ok).sum()),
        "empty_feature_count": int(plan_df["empty_feature"].sum()),
        "total_rows": int(len(plan_df)),
        "experiment_counts": plan_df.groupby("experiment").size().to_dict(),
        "group_counts": {f"{k[0]}|{k[1]}": int(v) for k, v in plan_df.groupby(["experiment", "experiment_group"]).size().items()},
        "include_counts": {f"{k[0]}|{k[1]}": int(v) for k, v in plan_df.groupby(["experiment", "include_in_main_metric"]).size().items()},
        "roi_size_distribution": sizes,
        "repeated_asset_count": int((asset_counts > 1).sum()),
        "repeated_asset_max_rows": int(asset_counts.max()),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / "feature_extraction_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
