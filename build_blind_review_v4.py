# -*- coding: utf-8 -*-
"""Build third blind review batch: hard cases from unjudged pool."""
from __future__ import annotations
import hashlib, json, time, shutil
from pathlib import Path
from urllib.request import Request, urlopen
import numpy as np
import pandas as pd
from PIL import Image
import server

BASE = Path(__file__).resolve().parent
EXP = BASE / "offline_e2a/experiments"
SRC = EXP / "competitor_own_ranker_v1/dataset_v4.csv"
OOF = EXP / "competitor_own_ranker_v1/oof_predictions_v4.csv"
OUT = EXP / "competitor_own_blind_review_v4"
WEB = OUT / "web_review"; IMG = WEB / "images"; IMG.mkdir(parents=True, exist_ok=True)
CACHE = BASE / "p2_cache"


def h(u): return hashlib.sha1(str(u or "").encode("utf-8")).hexdigest()
def get_bytes(url):
    if not url: return None
    p = CACHE / (h(url) + ".img")
    if p.exists() and p.stat().st_size > 100: return p.read_bytes()
    for _ in range(2):
        try:
            req = Request(url, headers={"User-Agent":"Mozilla/5.0"})
            with urlopen(req, timeout=20) as r: data = r.read()
            if len(data) > 100:
                p.write_bytes(data); return data
        except Exception: time.sleep(.4)
    return None
def save_jpg(data, path):
    if not data:
        Image.new("RGB",(600,600),(225,225,225)).save(path,quality=88); return False
    try:
        from io import BytesIO
        im=Image.open(BytesIO(data)).convert("RGB"); im.thumbnail((900,900),Image.Resampling.LANCZOS); im.save(path,quality=88); return True
    except Exception:
        Image.new("RGB",(600,600),(225,225,225)).save(path,quality=88); return False


def main():
    d=pd.read_csv(SRC,encoding="utf-8-sig",dtype=str,keep_default_na=False)
    o=pd.read_csv(OOF,encoding="utf-8-sig",dtype=str,keep_default_na=False)
    for c in ["baseline","logistic","hgb"]: o[c]=pd.to_numeric(o[c],errors="coerce").fillna(0)
    d=d.reset_index(drop=True); o=o.reset_index(drop=True)
    d["base_p"]=o["baseline"]; d["logit_p"]=o["logistic"]; d["hgb_p"]=o["hgb"]
    d["hardness"]=(d.base_p.astype(float)-0.71).abs() + 0.4*(d.base_p.astype(float)-d.hgb_p.astype(float)).abs() + 0.4*(d.base_p.astype(float)-d.logit_p.astype(float)).abs()
    pool=d[d.human_reviewed_v4!="yes"].sort_values("hardness").copy()
    idx=server.load_index(); pos={(k.get("source_type"),str(k.get("source_key"))):k for k in idx["keys"]}
    data=[]; rows=[]; missing=[]; seq=0
    for _,x in pool.iterrows():
        if len(data)>=12: break
        mk=pos.get((x.source_type,str(x.source_key))) or {}; ok=pos.get(("ods",str(x.own_source_key))) or {}
        murl=mk.get("img_url",""); ourl=ok.get("img_url","")
        if not murl or not ourl: missing.append((x.source_key,x.own_source_key,'no_index_url')); continue
        seq+=1; rid=f"B4_{seq:03d}"
        mfile=IMG/f"{rid}_market.jpg"; ofile=IMG/f"{rid}_own.jpg"
        if not save_jpg(get_bytes(murl),mfile) or not save_jpg(get_bytes(ourl),ofile):
            missing.append((x.source_key,x.own_source_key,'download')); seq-=1; continue
        data.append({"id":rid,"score":float(x.base_p),"market_img":f"images/{mfile.name}","own_img":f"images/{ofile.name}"})
        rows.append({"review_id":rid,"source_type":x.source_type,"source_key":x.source_key,"own_source_key":x.own_source_key,"score":x.base_p,"old_verdict":x.verdict_v4,"note_old":x.human_note_v4,"market_img_url":murl,"own_img_url":ourl})
    (WEB/"data.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT/"blind_review_pairs_v3.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(rows)[["review_id","source_type","source_key","own_source_key","score","old_verdict"]].to_csv(OUT/"hidden_answer_key_v3.csv",index=False,encoding="utf-8-sig")
    shutil.copy2(EXP/"competitor_own_blind_review_v2/web_review/index.html", WEB/"index.html")
    html=(WEB/"index.html").read_text(encoding="utf-8").replace("competitor_own_blind_review_v2","competitor_own_blind_review_v4")
    (WEB/"index.html").write_text(html,encoding="utf-8")
    print("selected",len(data),"missing",len(missing),"score range",min(x["score"] for x in data),max(x["score"] for x in data))

if __name__=="__main__": main()
