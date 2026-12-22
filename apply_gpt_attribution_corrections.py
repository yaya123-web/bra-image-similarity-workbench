# -*- coding: utf-8 -*-
"""应用 ChatGPT 对 P01-P19 视觉归因的三处修正，并生成 E2-A 标注模板。"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
R = BASE / "e2a_review"
CSV = R / "priority19_visual_checklist.csv"
SUM = R / "e2a_visual_attribution_summary.json"


def confidence(x: str) -> str:
    if x == "高":
        return "high"
    if x == "中高":
        return "high"
    if x == "中":
        return "medium"
    return "low"


def main():
    df = pd.read_csv(CSV, encoding="utf-8-sig", dtype=str, keep_default_na=False)

    # New fields requested by GPT
    new_cols = [
        "corrected_verdict", "label_confidence", "label_evidence", "mapping_confidence",
        "asset_reuse_or_style_mapping", "primary_root_cause", "secondary_root_causes",
        "pair_review_note", "next_action_group", "need_zoom",
    ]
    for c in new_cols:
        if c not in df.columns:
            df[c] = ""

    group_map = {
        **{p: "A" for p in ["P08", "P09", "P10", "P15", "P17", "P18"]},
        **{p: "B" for p in ["P01", "P05", "P06", "P07"]},
        **{p: "C" for p in ["P02", "P03", "P04", "P11", "P12", "P16"]},
        **{p: "D" for p in ["P13", "P14", "P19"]},
    }

    for i, r in df.iterrows():
        pid = r["priority_id"]
        df.loc[i, "corrected_verdict"] = r["verdict"]
        df.loc[i, "label_confidence"] = confidence(r.get("归因置信度", "中"))
        df.loc[i, "label_evidence"] = "图片视觉 + 人工复核"
        df.loc[i, "primary_root_cause"] = r["根因结论_主因"][:1] if r["根因结论_主因"] else ""
        df.loc[i, "secondary_root_causes"] = r["根因结论_次因"]
        df.loc[i, "pair_review_note"] = r["备注"]
        df.loc[i, "next_action_group"] = group_map.get(pid, "")
        df.loc[i, "need_zoom"] = r.get("需放大复核", "否")
        df.loc[i, "mapping_confidence"] = "unknown"
        df.loc[i, "asset_reuse_or_style_mapping"] = "unknown"

    # GPT correction 1: P02/P03 label confirmed, mapping NOT confirmed
    for pid in ["P02", "P03"]:
        m = df["priority_id"] == pid
        df.loc[m, "标签可信度"] = "人工复核确认 diff（原 same 标签错误）"
        df.loc[m, "mapping_confidence"] = "unknown"
        df.loc[m, "asset_reuse_or_style_mapping"] = "unknown"
        df.loc[m, "是否疑似标签映射问题"] = "标签已确认；映射待核验"
        df.loc[m, "备注"] = (
            "标签问题已确认；映射问题未确认。两对共用市场图和候选图但候选款号不同，"
            "需核对商品主图 URL、图片哈希和原始商品记录：可能是图片资产复用，也可能是不同商品使用同一展示图。"
        )
        df.loc[m, "pair_review_note"] = df.loc[m, "备注"]

    # GPT correction 2: P09 same retained; add asset reuse / style mapping flag
    m = df["priority_id"] == "P09"
    df.loc[m, "标签可信度"] = "确认 same（保留）"
    df.loc[m, "mapping_confidence"] = "suspicious"
    df.loc[m, "asset_reuse_or_style_mapping"] = "yes_suspected"
    df.loc[m, "是否疑似标签映射问题"] = "否（资产复用待核验）"
    df.loc[m, "备注"] = (
        "保留 same。GJ3797/LS3797/MR3797 使用相同候选图或近似素材，"
        "可能是供应商编码、SKU 编码或素材复用；不要将款号差异学习成结构差异。"
    )
    df.loc[m, "pair_review_note"] = df.loc[m, "备注"]

    # GPT correction 3: P12 label is data root cause; structure difference is visual evidence
    m = df["priority_id"] == "P12"
    df.loc[m, "标签可信度"] = "人工复核确认 diff（原 same 标签错误）"
    df.loc[m, "mapping_confidence"] = "unknown"
    df.loc[m, "asset_reuse_or_style_mapping"] = "unknown"
    df.loc[m, "是否疑似标签映射问题"] = "标签已确认；映射待核验"
    df.loc[m, "结构差异"] = (
        "前开扣、聚拢杯型与细肩带哺乳背心之间存在明显款式构造差异；"
        "结构差异是视觉证据，不改变 ⑦ 标签问题为主因的判断。"
    )
    df.loc[m, "备注"] = (
        "标签修正为数据根因；结构差异作为该对的视觉证据和后续结构属性负样本。"
        "主因保持 ⑦，无需改为 ④。"
    )
    df.loc[m, "pair_review_note"] = df.loc[m, "备注"]

    # P04 label confirmed, mapping still unknown
    m = df["priority_id"] == "P04"
    df.loc[m, "标签可信度"] = "人工复核确认 diff（原 same 标签错误）"
    df.loc[m, "mapping_confidence"] = "unknown"
    df.loc[m, "asset_reuse_or_style_mapping"] = "unknown"

    # P11 low-confidence hard negative
    m = df["priority_id"] == "P11"
    df.loc[m, "label_confidence"] = "low"
    df.loc[m, "备注"] = "低置信度困难负例；看清原图前不要作为强监督样本。"
    df.loc[m, "pair_review_note"] = df.loc[m, "备注"]

    df.to_csv(CSV, index=False, encoding="utf-8-sig")

    # Update summary JSON with GPT corrections and route priority
    s = json.loads(SUM.read_text(encoding="utf-8"))
    s["gpt_corrections_applied"] = [
        "P02/P03：标签问题已确认，映射问题仍待核验；新增 mapping_confidence=unknown。",
        "P09：保留 same，新增 asset_reuse_or_style_mapping=yes_suspected；款号差异不作为结构差异。",
        "P12：主因保持 7 标签问题；前开扣/聚拢杯型 vs 细肩带哺乳背心作为结构视觉证据。",
    ]
    s["route_recommendation"] = {
        "第一优先：文胸部位定位与结构属性标注": "目标：让系统关注版型结构而非颜色、姿势、背景和文案。先用 A/B/C/D 四组建立部位标注基准集，再做小规模区域裁剪特征实验；暂不训练大模型，不改线上。",
        "第二优先：商品区域分离小规模验证": "P13/P14/P19 为主验证集，比较原图和商品区域裁剪后的 v4 表达；不马上训练分割模型。",
        "前置质量门槛：数据修正与去重": "P02/P03/P04/P12 使用修正标签，旧标签仅留修订历史；P02/P03 与 P09 需核对主图 URL、图片哈希、商品身份和素材复用关系。",
        "暂缓：多视图候选聚合": "P05-P07 多图重复，P08-P10 同一候选图跨款号复用；先做图片去重、归属确认和视角多样性验证，再决定是否聚合。",
    }
    s["next_round_groups"] = {
        "A 颜色/印花/款式不变性": ["P08", "P09", "P10", "P15", "P17", "P18"],
        "B 拍摄形态变化": ["P01", "P05", "P06", "P07"],
        "C 结构困难负样本": ["P02", "P03", "P04", "P11", "P12", "P16"],
        "D 商品区域和背景干扰": ["P13", "P14", "P19"],
    }
    s["annotation_fields_recommended"] = {
        "pair_level": ["corrected_verdict", "label_confidence", "label_evidence", "mapping_confidence", "primary_root_cause", "secondary_root_causes", "pair_review_note"],
        "image_level": ["photo_view_type", "product_count", "product_bbox", "product_visible_ratio", "text_occlusion_ratio", "background_interference", "occlusion_level", "image_quality", "image_asset_hash"],
        "part_level": ["左右罩杯", "鸡心", "杯口", "肩带", "下扒", "侧比/侧翼", "杯垫/杯面", "表面工艺", "前后连接"],
        "pair_structure": ["cup_shape_relation", "gore_relation", "neckline_relation", "strap_relation", "underband_relation", "side_wing_relation", "surface_technique_relation", "color_pattern_only_difference", "structure_visible_enough"],
    }
    s["acceptance_conditions"] = [
        "标注质量：两名标注人员对 same/diff 及关键结构判定一致性达到可接受水平；无法判断样本独立记录，不强行并入训练。",
        "视觉验证：商品区域裁剪和部位级表示能够解释 P13/P14/P19 干扰，并区分 P15/P16 真实结构差异。",
        "模型验证：后续仍按分组 OOF、固定 FPR 对齐、商品组 Bootstrap 95% CI 评估；目标仍是相同 FPR 下提升 same recall。",
        "E1 仍判定失败，不把 Patch 排序器带入 E2，也不作为新模型主干。",
    ]
    SUM.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    print("updated", CSV)
    print("updated", SUM)


if __name__ == "__main__":
    main()
