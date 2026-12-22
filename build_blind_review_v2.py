# -*- coding: utf-8 -*-
"""Build second blind review batch from unjudged uncertain band."""
from __future__ import annotations
import hashlib, json, time
from pathlib import Path
from urllib.request import Request, urlopen
import pandas as pd
from PIL import Image
import server

BASE = Path(__file__).resolve().parent
EXP = BASE / "offline_e2a/experiments"
SRC = EXP / "competitor_own_ranker_v1/dataset_v2.csv"
REV = EXP / "competitor_own_blind_review_v1/human_review_merged_v1.csv"
OUT = EXP / "competitor_own_blind_review_v2"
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
    r=pd.read_csv(REV,encoding="utf-8-sig",dtype=str,keep_default_na=False)
    done=set(zip(r.source_type,r.source_key,r.own_source_key))
    d["score_f"]=pd.to_numeric(d.judged_score,errors="coerce").fillna(0)
    pool=d[d.human_reviewed=="no"].copy()
    pool=pool[[ (a,b,c) not in done for a,b,c in zip(pool.source_type,pool.source_key,pool.own_source_key) ]]
    core=pool[(pool.score_f>=0.65)&(pool.score_f<=0.78)].sort_values("score_f",key=lambda s:(s-0.70).abs()).head(16)
    low=pool[(pool.score_f>=0.60)&(pool.score_f<0.65)].head(4)
    high=pool[(pool.score_f>0.78)&(pool.score_f<=0.86)].head(4)
    sel=pd.concat([core,low,high]).drop_duplicates(["source_type","source_key","own_source_key"]).reset_index(drop=True)
    overflow=pool[(pool.score_f>=0.60)&(pool.score_f<=0.86)].copy()
    cand=pd.concat([sel,overflow]).drop_duplicates(["source_type","source_key","own_source_key"]).reset_index(drop=True)
    idx=server.load_index(); pos={(k.get("source_type"),str(k.get("source_key"))):k for k in idx["keys"]}
    data=[]; rows=[]; missing=[]; seq=0
    for _,x in cand.iterrows():
        if len(data)>=24: break
        mk=pos.get((x.source_type,str(x.source_key))) or {}; ok=pos.get(("ods",str(x.own_source_key))) or {}
        murl=mk.get("img_url",""); ourl=ok.get("img_url","")
        seq+=1; rid=f"B2_{seq:03d}"
        mfile=IMG/f"{rid}_market.jpg"; ofile=IMG/f"{rid}_own.jpg"
        if not save_jpg(get_bytes(murl),mfile) or not save_jpg(get_bytes(ourl),ofile): missing.append(rid); continue
        data.append({"id":rid,"score":float(x.score_f),"market_img":f"images/{mfile.name}","own_img":f"images/{ofile.name}"})
        rows.append({"review_id":rid,"source_type":x.source_type,"source_key":x.source_key,"own_source_key":x.own_source_key,"score":x.score_f,"old_verdict":x.verdict_new,"market_img_url":murl,"own_img_url":ourl})
    (WEB/"data.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT/"blind_review_pairs_v2.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(rows)[["review_id","source_type","source_key","own_source_key","score","old_verdict"]].to_csv(OUT/"hidden_answer_key_v2.csv",index=False,encoding="utf-8-sig")
    import shutil
    shutil.copy2(EXP/"competitor_own_blind_review_v1/web_review/index.html", WEB/"index.html")
    html=(WEB/"index.html").read_text(encoding="utf-8").replace("competitor_own_blind_review_v1","competitor_own_blind_review_v2")
    (WEB/"index.html").write_text(html,encoding="utf-8")
    print("selected",len(data),"missing",missing,"score range",min(x["score"] for x in data),max(x["score"] for x in data))

if __name__=="__main__": main()
