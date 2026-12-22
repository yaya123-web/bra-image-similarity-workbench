# -*- coding: utf-8 -*-
"""Freeze qa_package_v3 after GPT second-round acceptance reworks."""
import json, shutil
from pathlib import Path
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
BASE=Path(__file__).resolve().parent
SRC=BASE/"offline_e2a/geometry_review/qa_package_v2"
OUT=BASE/"offline_e2a/geometry_review/qa_package_v3"
if OUT.exists(): shutil.rmtree(OUT)
shutil.copytree(SRC,OUT)
UNIQ=pd.read_csv(BASE/"offline_e2a/labels/unique_image_assets.csv",encoding="utf-8-sig",dtype=str,keep_default_na=False).set_index("image_id",drop=False).to_dict(orient="index")
def font(sz):
    try: return ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",sz)
    except: return ImageFont.load_default()
b=pd.read_csv(OUT/"bbox_review.csv",encoding="utf-8-sig",dtype=str,keep_default_na=False)
m=pd.read_csv(OUT/"measurement_review.csv",encoding="utf-8-sig",dtype=str,keep_default_na=False)
rework=[]
# 1. IMG027 product boxes: broader, still two separate products
new_boxes={
 "product_top_white":"130,70,790,590",
 "product_bottom_green":"260,300,910,900",
}
for name,box in new_boxes.items():
    mask=(b.image_id=="IMG027")&(b.name==name)
    old=b.loc[mask,"bbox_norm_0_1000"].iloc[0]
    b.loc[mask,"bbox_norm_0_1000"]=box
    b.loc[mask,"status"]="reviewed_candidate_v3"
    b.loc[mask,"note"]="rework v3: expanded to cover full product outline including straps and right edge"
    rework.append({"image_id":"IMG027","item":name,"rework":"expand product bbox","old":old,"new":box,"status":"reviewed_candidate_v3"})
# 2. IMG007 five rows box_type product -> part
names=["杯口","肩带_左","肩带_右","侧比/侧翼_左","侧比/侧翼_右"]
for name in names:
    mask=(b.image_id=="IMG007")&(b.name==name)
    old=b.loc[mask,"box_type"].iloc[0]
    b.loc[mask,"box_type"]="part"
    b.loc[mask,"status"]="reviewed_candidate_v3"
    b.loc[mask,"note"]="rework v3: box_type corrected from product to part"
    rework.append({"image_id":"IMG007","item":name,"rework":"fix box_type","old":old,"new":"part","status":"reviewed_candidate_v3"})
# 3. Clear reviewed_value for non-measured statuses
bad=m["measurement_status"].isin(["not_measurable","not_visible","uncertain"])
for i in m[bad & (m.reviewed_value!="")].index:
    old=m.loc[i,"reviewed_value"]
    m.loc[i,"reviewed_value"]=""
    m.loc[i,"note"]=(m.loc[i,"note"]+" | rework v3: value cleared because status is "+m.loc[i,"measurement_status"]).strip(" |")
    rework.append({"image_id":m.loc[i,"image_id"],"item":m.loc[i,"continuous_name"],"rework":"clear value for non-measured status","old":old,"new":"","status":m.loc[i,"measurement_status"]})
b.to_csv(OUT/"bbox_review.csv",index=False,encoding="utf-8-sig")
m.to_csv(OUT/"measurement_review.csv",index=False,encoding="utf-8-sig")
pd.DataFrame(rework).to_csv(OUT/"rework_summary_v3.csv",index=False,encoding="utf-8-sig")
# regenerate IMG027 overlay only
iid="IMG027"; u=UNIQ[iid]; im=Image.open(u["original_path"]).convert("RGB")
scale=min(1100/im.width,1100/im.height,1.0); disp=im.resize((int(im.width*scale),int(im.height*scale)),Image.Resampling.LANCZOS)
bar=46; canvas=Image.new("RGB",(disp.width,disp.height+bar),"white"); canvas.paste(disp,(0,bar)); d=ImageDraw.Draw(canvas); d.text((10,10),f"{iid} | reviewed candidate v3 boxes",fill="black",font=font(22))
COLORS={"product":"magenta","左右罩杯":"red","鸡心":"orange","杯口":"yellow","肩带":"lime","肩带_左":"lime","肩带_右":"lime","下扒":"cyan","侧比/侧翼":"blue","侧比/侧翼_左":"blue","侧比/侧翼_右":"blue"}
for _,r in b[b.image_id==iid].iterrows():
    x1,y1,x2,y2=[int(v) for v in r.bbox_norm_0_1000.split(",")]
    px=[int(x1/1000*disp.width),int(y1/1000*disp.height),int(x2/1000*disp.width),int(y2/1000*disp.height)]
    col=COLORS.get(r["name"],"magenta" if r.box_type=="product" else "red")
    d.rectangle([px[0],px[1]+bar,px[2],px[3]+bar],outline=col,width=4); d.text((px[0],max(bar,px[1]+bar-24)),r["name"],fill=col,font=font(15))
canvas.save(OUT/"bbox_overlay/IMG027_bbox_review_v3.jpg",quality=92)
# QA checks
box_out_of_range=[]
for _,r in b.iterrows():
    try: v=[int(x) for x in r.bbox_norm_0_1000.split(",")]
    except: continue
    if any(x<0 or x>1000 for x in v): box_out_of_range.append(r.image_id+"|"+r["name"])
type_conflict=[]
for _,r in b.iterrows():
    if r.box_type=="product" and not str(r["name"]).startswith(("product","bra_")): type_conflict.append(r.image_id+"|"+r["name"])
value_status_conflict=m[m.measurement_status.isin(["not_measurable","not_visible","uncertain"]) & (m.reviewed_value!="")]
report={
 "status":"qa_package_v3_frozen_pending_experiment_start",
 "formal_annotations_modified":False,
 "experiments_started":False,
 "bbox_rows":int(len(b)),"measurement_rows":int(len(m)),"rework_rows":int(len(rework)),
 "checks":{"box_out_of_range":box_out_of_range,"box_type_name_conflicts":type_conflict,"non_measured_value_conflicts":int(len(value_status_conflict))},
 "reworked_overlays":["bbox_overlay/IMG027_bbox_review_v3.jpg"],
 "unchanged_from_v2":"All other accepted boxes and overlays retained unchanged.",
}
(OUT/"qa_report_v3.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(report,ensure_ascii=False,indent=2))
