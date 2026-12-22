# -*- coding: utf-8 -*-
"""Generate E2-A annotation templates from the corrected P01-P19 checklist."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
R = BASE / "e2a_review"
PRIORITY = R / "priority19_visual_checklist.csv"
PAIRS_CSV = Path("C:/Users/HZ/Desktop/无标题.csv")
IDX = BASE / "image_index_dinov3_ft_v4"
CACHE = BASE / "p2_cache"

PARTS = [
    "左右罩杯", "鸡心", "杯口", "肩带", "下扒",
    "侧比/侧翼", "杯垫/杯面", "表面工艺", "前后连接",
]


def s(v) -> str:
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v).strip()


def clean_url(u: str) -> str:
    u = s(u)
    return "https:" + u if u.startswith("//") else u


def split_pair(pk: str):
    left, right = pk.split("|", 1)
    st, sk = left.split(":", 1)
    if right.startswith("jst:"):
        return st, sk, "jst", right[4:]
    return st, sk, "ods", right


def file_hash(url: str) -> tuple[str, str]:
    u = clean_url(url)
    if not u:
        return "", ""
    uh = hashlib.sha1(u.encode("utf-8")).hexdigest()
    p = CACHE / (uh + ".img")
    if p.exists():
        try:
            return uh, hashlib.sha1(p.read_bytes()).hexdigest()
        except Exception:
            return uh, ""
    return uh, ""


def main():
    pr = pd.read_csv(PRIORITY, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    pairs = pd.read_csv(PAIRS_CSV, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    pairs_by_key = pairs.set_index("pair_key", drop=False).to_dict(orient="index")

    keys = json.loads((IDX / "keys.json").read_text(encoding="utf-8"))
    keymap, stylemap = {}, {}
    for k in keys:
        st, sk, sc = s(k.get("source_type")), s(k.get("source_key")), s(k.get("style_code"))
        keymap.setdefault((st, sk), k)
        if sc:
            stylemap.setdefault(sc, k)
    z = np.load(IDX / "jst_multi.npz", allow_pickle=True)
    multi_by_style = {}
    for row in z["keys"].tolist():
        multi_by_style.setdefault(s(row[0]), []).append(s(row[1]))

    # 1. pair-level template
    pair_cols = [
        "priority_id", "pair_key", "corrected_verdict", "label_confidence", "label_evidence",
        "mapping_confidence", "asset_reuse_or_style_mapping", "primary_root_cause",
        "secondary_root_causes", "pair_review_note", "next_action_group", "need_zoom",
        "image_asset_relationship_note", "reviewer", "review_date",
    ]
    for c in pair_cols:
        if c not in pr.columns:
            pr[c] = ""
    pair_out = pr[pair_cols].copy()
    pair_out.to_csv(R / "annotation_pair_level.csv", index=False, encoding="utf-8-sig")

    # 2. image-level template
    image_rows = []
    image_meta = []
    for _, r in pr.iterrows():
        pk = r["pair_key"]
        pid = r["priority_id"]
        src = pairs_by_key.get(pk, {})
        mt, mk, ct, ck = split_pair(pk)
        market_url = clean_url(src.get("market_img_url", ""))
        cand_urls = []
        if ct == "jst":
            k = keymap.get(("jst", ck)) or stylemap.get(ck)
            if k:
                cand_urls.append(("candidate_main", clean_url(k.get("img_url", ""))))
            for i, u in enumerate(multi_by_style.get(ck, [])[:2], 1):
                if u and u != (cand_urls[0][1] if cand_urls else ""):
                    cand_urls.append((f"candidate_multi_{i}", clean_url(u)))
        else:
            k = keymap.get(("ods", ck))
            url = clean_url(k.get("img_url", "")) if k else clean_url(src.get("own_img_url", ""))
            cand_urls.append(("candidate_main", url))

        entries = [("query", market_url)] + cand_urls
        for role, url in entries:
            url_hash, content_hash = file_hash(url)
            image_id = f"{pid}_{role}"
            image_rows.append({
                "image_id": image_id,
                "priority_id": pid,
                "pair_key": pk,
                "role": role,
                "image_url": url,
                "image_url_hash": url_hash,
                "image_asset_hash": content_hash,
                "photo_view_type": "",
                "product_count": "",
                "product_bbox": "",
                "product_visible_ratio": "",
                "text_occlusion_ratio": "",
                "background_interference": "",
                "occlusion_level": "",
                "image_quality": "",
                "note": "",
            })
            image_meta.append((pid, role))
    image_df = pd.DataFrame(image_rows)
    image_df.to_csv(R / "annotation_image_level.csv", index=False, encoding="utf-8-sig")

    # 3. part-level template
    part_rows = []
    for _, im in image_df.iterrows():
        for part in PARTS:
            part_rows.append({
                "image_id": im["image_id"],
                "priority_id": im["priority_id"],
                "role": im["role"],
                "part": part,
                "visibility": "",
                "value": "",
                "normalized_measure": "",
                "note": "",
            })
    pd.DataFrame(part_rows).to_csv(R / "annotation_part_level.csv", index=False, encoding="utf-8-sig")

    # 4. pair-level structure comparison template
    struct_cols = [
        "priority_id", "pair_key", "corrected_verdict", "next_action_group",
        "cup_shape_relation", "gore_relation", "neckline_relation", "strap_relation",
        "underband_relation", "side_wing_relation", "surface_technique_relation",
        "color_pattern_only_difference", "structure_visible_enough", "reviewer", "review_date",
    ]
    st = pr[["priority_id", "pair_key", "corrected_verdict", "next_action_group"]].copy()
    for c in struct_cols:
        if c not in st.columns:
            st[c] = ""
    st = st[struct_cols]
    # Light prefills; annotators must confirm/correct.
    st.loc[st["next_action_group"] == "A", "color_pattern_only_difference"] = "yes_candidate"
    st.loc[st["priority_id"] == "P09", "color_pattern_only_difference"] = "yes_candidate_asset_reuse"
    st.loc[st["priority_id"] == "P16", "cup_shape_relation"] = "different_candidate"
    st.loc[st["priority_id"] == "P16", "strap_relation"] = "different_candidate"
    st.loc[st["priority_id"] == "P11", "structure_visible_enough"] = "partial"
    st.to_csv(R / "annotation_pair_structure.csv", index=False, encoding="utf-8-sig")

    # 5. plan JSON
    plan = {
        "phase": "E2-A first stage",
        "primary_direction": "文胸部位定位与结构属性标注",
        "secondary_direction": "商品区域分离小规模 ROI 对照",
        "deferred": "多视图候选聚合：先做图片去重、归属确认和视角多样性验证",
        "prerequisite": "数据修正与资产关系核验：P02/P03/P04/P12 使用修正标签；P02/P03/P09 核对主图 URL、图片哈希和商品身份",
        "groups": {
            "A": {"name": "颜色、印花和款式不变性", "pairs": ["P08", "P09", "P10", "P15", "P17", "P18"], "target": "标注杯型/鸡心/杯口/肩带连接位置/下扒侧比是否一致"},
            "B": {"name": "拍摄形态变化", "pairs": ["P01", "P05", "P06", "P07"], "target": "标注商品主体位置和可见程度；核验多图是否有真正新视角"},
            "C": {"name": "结构困难负样本", "pairs": ["P02", "P03", "P04", "P11", "P12", "P16"], "target": "标注杯型、鸡心、肩带、下扒差异；P11 低置信度，不作为强监督"},
            "D": {"name": "商品区域和背景干扰", "pairs": ["P13", "P14", "P19"], "target": "标注商品区域边界、多件数量、文案遮挡位置，作为 ROI 试验集"},
        },
        "annotation_files": {
            "pair_level": "annotation_pair_level.csv",
            "image_level": "annotation_image_level.csv",
            "part_level": "annotation_part_level.csv",
            "pair_structure": "annotation_pair_structure.csv",
        },
        "additional_sample_target": {
            "跨颜色/跨印花 same": 10,
            "跨模特/跨拍摄 same": 8,
            "结构近似 diff": 10,
            "背景/文字/多商品干扰": 6,
            "数据映射疑点": 4,
            "principle": "同一商品组内的 pair 归为一个标注簇；训练和测试按商品组隔离。",
        },
        "acceptance": [
            "标注一致性达到可接受水平；无法判断样本独立记录，不强行并入训练。",
            "商品区域裁剪和部位级表示解释 P13/P14/P19 干扰，并区分 P15/P16 结构差异。",
            "模型验证按分组 OOF、固定 FPR、商品组 Bootstrap 95% CI；目标是相同 FPR 下提升 same recall。",
            "E1 仍失败，不把 Patch 排序器带入 E2，也不作为新模型主干。",
        ],
    }
    (R / "e2a_next_round_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")

    print("pair rows", len(pair_out))
    print("image rows", len(image_df), "content hashes", int((image_df["image_asset_hash"] != "").sum()))
    print("part rows", len(part_rows))
    print("structure rows", len(st))
    print("wrote four templates and plan")


if __name__ == "__main__":
    main()
