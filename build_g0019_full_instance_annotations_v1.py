# -*- coding: utf-8 -*-
"""G0019 full instance-level annotations v1.

Demo asset is inherited from style_demo_v2. Remaining 4 content assets are annotated
with style_group/color_instance/product+4 parts. Overlaps are recorded separately.
No feature extraction, no training, no evaluation.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parent
P = BASE / "offline_e2a/experiments/features_v2_coverage/g0019_coverage_v1"
OUT = BASE / "offline_e2a/experiments/features_v2_coverage/g0019_instance_annotations_v1"
(OUT / "overlays").mkdir(parents=True, exist_ok=True)
FONT = "C:/Windows/Fonts/msyh.ttc"
COLORS = {"product": "magenta", "cup": "red", "neckline": "yellow", "strap": "lime", "underband": "cyan"}

def font(sz):
    try:
        return ImageFont.truetype(FONT, sz)
    except Exception:
        return ImageFont.load_default()

def fmt(v):
    return ",".join(str(int(x)) for x in v)

# Manual candidate boxes from grid review; provisional asset-scoped style groups.
ASSETS = {
    "G0019_query_a4fe75f27c": {
        "content_asset_hash": "78387757c7f353ae5e8e96978f49b9cfc75c0eb5",
        "side": "query", "verdict": "diff",
        "instances": [
            {"style_group": "G0019_SG_A4FE", "confidence": "medium", "id": "CI01", "color": "grey heart jacquard",
             "product": [115, 0, 705, 560],
             "parts": {"cup": [160, 230, 650, 480], "neckline": [180, 180, 650, 300], "strap": [250, 0, 620, 230], "underband": [150, 460, 650, 550]}},
            {"style_group": "G0019_SG_A4FE", "confidence": "medium", "id": "CI02", "color": "white polka dot",
             "product": [240, 300, 850, 870],
             "parts": {"cup": [300, 520, 820, 760], "neckline": [300, 470, 820, 600], "strap": [330, 300, 750, 520], "underband": [280, 770, 820, 850]}},
        ],
    },
    "G0019_query_060bde0768": {
        "content_asset_hash": "8742f86496421a8b5cf8dbb665c206851a6187d9",
        "side": "query", "verdict": "same",
        "instances": [
            {"style_group": "G0019_SG_060B", "confidence": "medium", "id": "CI01", "color": "blue check",
             "product": [420, 20, 810, 390], "parts": {"cup": [460, 170, 780, 340], "neckline": [450, 140, 790, 230], "strap": [500, 20, 750, 170], "underband": [450, 320, 790, 380]}},
            {"style_group": "G0019_SG_060B", "confidence": "medium", "id": "CI02", "color": "yellow floral",
             "product": [300, 150, 700, 450], "parts": {"cup": [340, 260, 660, 410], "neckline": [330, 230, 665, 310], "strap": [360, 150, 640, 260], "underband": [330, 390, 665, 445]}},
            {"style_group": "G0019_SG_060B", "confidence": "medium", "id": "CI03", "color": "white purple dots",
             "product": [240, 280, 650, 650], "parts": {"cup": [290, 400, 610, 580], "neckline": [280, 350, 620, 450], "strap": [300, 280, 580, 390], "underband": [280, 590, 620, 640]}},
            {"style_group": "G0019_SG_060B", "confidence": "medium", "id": "CI04", "color": "beige solid",
             "product": [350, 330, 740, 700], "parts": {"cup": [390, 460, 700, 630], "neckline": [380, 410, 710, 500], "strap": [400, 330, 680, 460], "underband": [380, 650, 710, 700]}},
            {"style_group": "G0019_SG_060B", "confidence": "medium", "id": "CI05", "color": "pink floral",
             "product": [300, 500, 720, 920], "parts": {"cup": [340, 640, 690, 840], "neckline": [330, 590, 700, 700], "strap": [340, 500, 660, 640], "underband": [330, 850, 700, 910]}},
        ],
    },
    "G0019_candidate_main_71aee3d6d0": {
        "content_asset_hash": "b78e0241f8e2ed060f3cc33a4b03ed9ab8d82454",
        "side": "candidate_main", "verdict": "diff",
        "instances": [
            {"style_group": "G0019_SG_71AE", "confidence": "high", "id": "CI01", "color": "beige heart",
             "product": [175, 70, 660, 450], "parts": {"cup": [215, 220, 625, 400], "neckline": [205, 180, 630, 280], "strap": [250, 70, 575, 210], "underband": [205, 405, 630, 450]}},
            {"style_group": "G0019_SG_71AE", "confidence": "high", "id": "CI02", "color": "pink heart",
             "product": [250, 330, 730, 700], "parts": {"cup": [290, 470, 690, 640], "neckline": [280, 420, 700, 520], "strap": [320, 330, 640, 470], "underband": [280, 655, 700, 700]}},
            {"style_group": "G0019_SG_71AE", "confidence": "high", "id": "CI03", "color": "white",
             "product": [180, 560, 700, 950], "parts": {"cup": [225, 690, 665, 890], "neckline": [215, 640, 675, 740], "strap": [240, 560, 620, 690], "underband": [215, 900, 675, 945]}},
            {"style_group": "uncertain", "confidence": "uncertain", "id": "CI04", "color": "grey folded",
             "product": [560, 0, 890, 370], "parts": {"cup": [610, 120, 850, 310], "neckline": [600, 90, 865, 190], "strap": [620, 0, 820, 130], "underband": [600, 330, 850, 365]}},
        ],
    },
    "G0019_query_030d395fd7": {
        "content_asset_hash": "ca199d51b7a5014c05c23b56f1a4905df861b8ee",
        "side": "query", "verdict": "same",
        "instances": [
            {"style_group": "G0019_SG_030D", "confidence": "medium", "id": "CI01", "color": "blue check",
             "product": [420, 20, 810, 390], "parts": {"cup": [460, 170, 780, 340], "neckline": [450, 140, 790, 230], "strap": [500, 20, 750, 170], "underband": [450, 320, 790, 380]}},
            {"style_group": "G0019_SG_030D", "confidence": "medium", "id": "CI02", "color": "yellow floral",
             "product": [300, 150, 700, 450], "parts": {"cup": [340, 260, 660, 410], "neckline": [330, 230, 665, 310], "strap": [360, 150, 640, 260], "underband": [330, 390, 665, 445]}},
            {"style_group": "G0019_SG_030D", "confidence": "medium", "id": "CI03", "color": "white purple dots",
             "product": [240, 280, 650, 650], "parts": {"cup": [290, 400, 610, 580], "neckline": [280, 350, 620, 450], "strap": [300, 280, 580, 390], "underband": [280, 590, 620, 640]}},
            {"style_group": "G0019_SG_030D", "confidence": "medium", "id": "CI04", "color": "beige solid",
             "product": [350, 330, 740, 700], "parts": {"cup": [390, 460, 700, 630], "neckline": [380, 410, 710, 500], "strap": [400, 330, 680, 460], "underband": [380, 650, 710, 700]}},
            {"style_group": "G0019_SG_030D", "confidence": "medium", "id": "CI05", "color": "pink floral",
             "product": [300, 500, 720, 920], "parts": {"cup": [340, 640, 690, 840], "neckline": [330, 590, 700, 700], "strap": [340, 500, 660, 640], "underband": [330, 850, 700, 910]}},
        ],
    },
}

OVERLAPS = [
    ("G0019_candidate_main_b42b12b421", "CI01", "CI02", "product+cup+underband", "yes", "yes", "true overlap; demo accepted"),
    ("G0019_candidate_main_b42b12b421", "CI01", "CI03", "product+strap+neckline", "yes", "yes", "uncertain instance; excluded from main"),
    ("G0019_candidate_main_b42b12b421", "CI02", "CI03", "product+underband", "partial", "partial", "uncertain instance; excluded from main"),
    ("G0019_query_a4fe75f27c", "CI01", "CI02", "product+cup+neckline+underband", "yes", "yes", "true overlap; text affects lower area"),
    ("G0019_query_060bde0768", "CI01", "CI02", "product+strap", "yes", "yes", "true overlap"),
    ("G0019_query_060bde0768", "CI02", "CI03", "product+neckline+cup", "yes", "yes", "true overlap"),
    ("G0019_query_060bde0768", "CI03", "CI04", "product+cup+underband", "yes", "yes", "true overlap"),
    ("G0019_query_060bde0768", "CI04", "CI05", "product+cup+underband", "yes", "yes", "true overlap; text affects underband"),
    ("G0019_candidate_main_71aee3d6d0", "CI01", "CI02", "product+neckline+underband", "yes", "yes", "true overlap"),
    ("G0019_candidate_main_71aee3d6d0", "CI02", "CI03", "product+strap+cup", "yes", "yes", "true overlap"),
    ("G0019_candidate_main_71aee3d6d0", "CI03", "CI04", "product+underband", "partial", "partial", "uncertain instance"),
    ("G0019_query_030d395fd7", "CI01", "CI02", "product+strap", "yes", "yes", "true overlap"),
    ("G0019_query_030d395fd7", "CI02", "CI03", "product+neckline+cup", "yes", "yes", "true overlap"),
    ("G0019_query_030d395fd7", "CI03", "CI04", "product+cup+underband", "yes", "yes", "true overlap"),
    ("G0019_query_030d395fd7", "CI04", "CI05", "product+cup+underband", "yes", "yes", "true overlap; text affects underband"),
]

def load_demo_rows():
    demo = pd.read_csv(P / "style_demo_v2/style_demo_v2_annotations.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    mapid = {
        "CI01": ("G0019_SG01_CI01", "high", "pink/beige heart print"),
        "CI02": ("G0019_SG01_CI02", "high", "white"),
        "CI03": ("G0019_SG_UNKNOWN_CI03", "uncertain", "grey polka dot"),
    }
    rows=[]
    for _,r in demo.iterrows():
        old = r.color_instance_id
        full_id, conf, color = mapid.get(old, (old, r.style_confidence, r.color_description))
        rows.append({
            "image_id": r.image_id, "content_asset_hash": r.content_asset_hash, "shared_url_hashes": r.shared_url_hashes,
            "style_group": r.style_group, "style_confidence": conf, "color_instance_id": full_id,
            "color_description": color, "box_type": r.box_type, "box_name": r.box_name,
            "bbox_norm_0_1000": r.bbox_norm_0_1000, "status": "accepted_demo", "note": r.note,
        })
    return rows

def draw_overlay(iid, ep, rows):
    im = Image.open(ep.original_path).convert("RGB").resize((900,900), Image.Resampling.LANCZOS)
    bar=42; canvas=Image.new("RGB",(900,942),"white"); canvas.paste(im,(0,bar)); d=ImageDraw.Draw(canvas)
    d.text((6,5),f"{iid} | asset {ep.image_asset_hash[:10]} | {ep.verdict}",fill="black",font=font(18))
    for _,r in rows.iterrows():
        x1,y1,x2,y2=[int(x) for x in r.bbox_norm_0_1000.split(",")]
        p=[x1*.9,y1*.9,x2*.9,y2*.9]
        col=COLORS[r.box_name] if r.box_name in COLORS else "magenta"
        d.rectangle([p[0],p[1]+bar,p[2],p[3]+bar],outline=col,width=3 if r.box_type=="part" else 4)
        if r.box_name=="product":
            d.text((p[0]+2,p[1]+bar+2),r.color_instance_id,fill=col,font=font(12))
    canvas.save(OUT/"overlays"/f"{iid}_instances_v1.jpg",quality=92)

def main():
    ep=pd.read_csv(P/"endpoint_assets.csv",encoding='utf-8-sig',dtype=str,keep_default_na=False)
    rows=load_demo_rows()
    for iid,meta in ASSETS.items():
        e=ep[ep.image_id==iid].iloc[0]
        for inst in meta["instances"]:
            base={
                "image_id": iid, "content_asset_hash": meta["content_asset_hash"],
                "shared_url_hashes": iid, "style_group": inst["style_group"],
                "style_confidence": inst["confidence"], "color_instance_id": inst["id"],
                "color_description": inst["color"],
            }
            rows.append({**base,"box_type":"product","box_name":"product","bbox_norm_0_1000":fmt(inst["product"]),"status":"manual_candidate_pending_review","note":"style/color instance annotation v1"})
            for part,box in inst["parts"].items():
                rows.append({**base,"box_type":"part","box_name":part,"bbox_norm_0_1000":fmt(box),"status":"manual_candidate_pending_review","note":"style/color instance annotation v1"})
    ann=pd.DataFrame(rows)
    ann.to_csv(OUT/"instance_annotations.csv",index=False,encoding='utf-8-sig')
    ov=pd.DataFrame(OVERLAPS,columns=["image_id","instance_a","instance_b","affected_parts","visibility_impact","measurement_impact","action"])
    ov.to_csv(OUT/"instance_overlap.csv",index=False,encoding='utf-8-sig')
    for iid in ASSETS:
        draw_overlay(iid, ep[ep.image_id==iid].iloc[0], ann[ann.image_id==iid])
    report={
        "status":"g0019_instance_annotations_v1_pending_review",
        "total_assets":5,"new_assets":4,"annotation_rows":int(len(ann)),
        "overlap_rows":int(len(ov)),
        "style_groups": sorted([x for x in ann.style_group.unique() if x!="uncertain"]),
        "uncertain_instances": int((ann.style_group=="uncertain").groupby(ann.color_instance_id).any().sum()),
        "roi_feature_extracted":False,"training":False,"evaluation":False,
    }
    (OUT/"annotation_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
