# -*- coding: utf-8 -*-
"""G0002 instance-level ROI candidate annotations v1.

Manual candidate boxes based on contact-grid review. No feature extraction.
Low-resolution 200/250px assets are explicitly excluded.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parent
P = BASE / "offline_e2a/experiments/features_v2_coverage/g0002_roi_annotations_v1"
OUT = P / "roi_candidates_v1"
(OUT / "overlays").mkdir(parents=True, exist_ok=True)
try:
    FONT = "C:/Windows/Fonts/msyh.ttc"
except Exception:
    FONT = ""
COLORS = {"product": "magenta", "cup": "red", "neckline": "yellow", "strap": "lime", "underband": "cyan"}

def font(sz):
    try:
        return ImageFont.truetype(FONT, sz)
    except Exception:
        return ImageFont.load_default()

def parts_from_product(b):
    x1,y1,x2,y2=b; w,h=x2-x1,y2-y1
    return {
        "cup": [x1+int(.14*w), y1+int(.25*h), x2-int(.14*w), y1+int(.67*h)],
        "neckline": [x1+int(.17*w), y1+int(.15*h), x2-int(.17*w), y1+int(.38*h)],
        "strap": [x1+int(.22*w), y1, x2-int(.22*w), y1+int(.28*h)],
        "underband": [x1+int(.17*w), y1+int(.63*h), x2-int(.17*w), min(1000, y1+int(.88*h))],
    }

# tile index -> instances. Most assets have one visible product instance.
# per-instance tuple: (style_group, confidence, color, product_bbox, note)
SPECS = {
0:  [("G0002_SG_00","high","pink lace",[190,420,730,800],"single product; text above/below not on product")],
1:  [("G0002_SG_01","medium","white/pink lace",[250,430,760,760],"single product; low-res 250px")],
2:  [("G0002_SG_02","high","red sports bra",[420,340,770,620],"single product; text top only")],
3:  [("G0002_SG_03","high","red lace",[340,480,740,820],"single product; text left only")],
4:  [("G0002_SG_04","high","red bralette",[340,480,720,800],"single product; text top/left")],
5:  [("G0002_SG_05","high","red push-up",[350,500,720,810],"single product; text top only")],
6:  [("G0002_SG_06","medium","grey/white",[200,370,355,650],"same-style color variant in 3-panel image"),
     ("G0002_SG_06","medium","brown",[375,370,540,650],"same-style color variant in 3-panel image"),
     ("G0002_SG_06","medium","beige",[590,370,745,650],"same-style color variant in 3-panel image")],
7:  [("G0002_SG_07","medium","white",[500,410,850,720],"single product; low-res 200px; back view not annotated")],
8:  [("G0002_SG_08","high","black polka dot",[430,450,830,800],"single product")],
9:  [("G0002_SG_09","high","yellow print",[250,440,720,760],"single product; text bottom")],
10: [("G0002_SG_10","high","pink sports",[340,480,710,780],"single product; text bottom")],
11: [("G0002_SG_11","medium","red lace",[350,480,720,800],"single product; low-res 200px")],
12: [("G0002_SG_12","high","nude seamless",[280,470,720,850],"single product; text top")],
13: [("G0002_SG_13","high","red VS bra",[390,480,710,800],"single product; text bottom")],
14: [("G0002_SG_14","medium","black leopard",[390,470,760,790],"single product; low-res 200px")],
15: [("G0002_SG_15","high","lavender lace",[300,470,720,820],"single product; text top/bottom")],
16: [("G0002_SG_16","medium","white lace",[230,430,500,800],"same-style color pair; low-res 200px"),
     ("G0002_SG_16","medium","pink lace",[520,430,790,800],"same-style color pair; low-res 200px")],
17: [("G0002_SG_17","high","beige lace",[330,470,720,800],"single product; text bottom")],
18: [("G0002_SG_18","high","beige ribbed",[200,380,800,900],"single product; large close-up")],
19: [("G0002_SG_19","high","black bra",[400,420,710,750],"single product; text left")],
20: [("G0002_SG_20","medium","red check",[390,470,730,800],"single product; low-res 200px")],
21: [("G0002_SG_21","high","white lace",[280,470,720,820],"single product; text top/bottom")],
22: [("G0002_SG_22","high","white lace",[300,470,730,820],"single product")],
23: [("G0002_SG_23","high","red VS lace",[350,480,720,800],"single product; text bottom")],
24: [("G0002_SG_24","high","red bra",[250,440,720,800],"single product; text left")],
25: [("G0002_SG_25","high","red bra",[350,430,730,800],"single product; text bottom-left")],
}

def main():
    u=pd.read_csv(P/"unique_content_assets.csv",encoding='utf-8-sig',dtype=str,keep_default_na=False)
    rows=[]
    for idx,specs in SPECS.items():
        r=u.iloc[idx]
        ch=r.content_hash
        size=Image.open(r.cache_path).size
        low_res=min(size)<=250
        for ci,(sg,conf,color,pb,note) in enumerate(specs,1):
            cid=f"{sg}_CI{ci:02d}"
            base={"tile_index":idx,"image_id":f"G0002_TILE_{idx:02d}_{ch[:10]}","content_hash":ch,
                  "url_hash":r.url_hash,"verdict":r.verdict,"side":r.side,"style_group":sg,
                  "style_confidence":conf,"color_instance_id":cid,"color_description":color,
                  "source_image":r.cache_path,"image_w":size[0],"image_h":size[1],
                  "low_resolution":low_res,"note":note}
            rows.append({**base,"box_type":"product","box_name":"product","bbox_norm_0_1000":",".join(map(str,pb)),"status":"manual_candidate_pending_review"})
            for part,box in parts_from_product(pb).items():
                rows.append({**base,"box_type":"part","box_name":part,"bbox_norm_0_1000":",".join(map(str,box)),"status":"manual_candidate_pending_review"})
    ann=pd.DataFrame(rows)
    ann.to_csv(OUT/"roi_candidates.csv",index=False,encoding='utf-8-sig')

    # Asset-level review summary
    inst=ann.drop_duplicates(['tile_index','color_instance_id'])
    review=[]
    for idx,g in inst.groupby('tile_index'):
        low=bool(g.low_resolution.iloc[0])
        status="low_resolution_excluded" if low else ("multi_color_candidate_pending_review" if len(g)>1 else "single_product_candidate_pending_review")
        review.append({"tile_index":idx,"content_hash":g.content_hash.iloc[0],"instances":len(g),"low_resolution":low,
                       "review_status":status,"clean_roi":False if low else bool(len(g)==1),
                       "note":g.note.iloc[0]})
    pd.DataFrame(review).to_csv(OUT/"asset_review.csv",index=False,encoding='utf-8-sig')

    # Overlays per tile
    for idx in range(len(u)):
        r=u.iloc[idx]; sub=ann[ann.tile_index==idx]
        im=Image.open(r.cache_path).convert('RGB').resize((800,800),Image.Resampling.LANCZOS)
        bar=44; c=Image.new('RGB',(800,844),'white'); c.paste(im,(0,bar)); d=ImageDraw.Draw(c)
        d.text((6,5),f"G0002 tile {idx} | {r.content_hash[:10]} | {r.verdict} | {r.side}",fill='black',font=font(18))
        for _,x in sub.iterrows():
            p=[int(float(v)/1000*800) for v in x.bbox_norm_0_1000.split(',')]
            col=COLORS.get(x.box_name,'red')
            d.rectangle([p[0],p[1]+bar,p[2],p[3]+bar],outline=col,width=3 if x.box_type=='part' else 4)
            if x.box_name=='product': d.text((p[0]+2,p[1]+bar+2),x.color_instance_id,fill=col,font=font(12))
        c.save(OUT/'overlays'/f"tile_{idx:02d}_{r.content_hash[:10]}.jpg",quality=92)

    report={"status":"G0002_ROI_CANDIDATES_PENDING_REVIEW","content_assets":int(len(u)),"instances":int(len(inst)),
            "annotation_rows":int(len(ann)),"low_resolution_assets":int(sum(1 for x in review if x['low_resolution'])),
            "multi_color_assets":int(sum(1 for x in review if x['instances']>1)),
            "roi_feature_extracted":False,"training":False,"evaluation":False}
    (OUT/'roi_candidate_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    print(pd.DataFrame(review).to_string(index=False))

if __name__=='__main__': main()
