# -*- coding: utf-8 -*-
"""用稳定的 md5 命名重新提取特征并存盘，供多划分验证复用。"""
from __future__ import annotations
import os,sys,hashlib,time,numpy as np,torch
os.environ["HF_HUB_OFFLINE"]="1"
sys.path.insert(0,".")
from PIL import Image
from transformers import AutoImageProcessor,Dinov2Model
import calib_cradio as cc
import yaml,pymysql

CACHE="calibration/metric_stable"; os.makedirs(CACHE,exist_ok=True)
cfg=yaml.safe_load(open("config.yaml",encoding="utf-8"))["mysql"]
c=pymysql.connect(host=cfg["host"],port=int(cfg.get("port",3306)),user=cfg["user"],password=cfg["password"],charset="utf8mb4",cursorclass=pymysql.cursors.DictCursor)
with c.cursor() as cur:
    cur.execute("""SELECT market_img_url,own_img_url,verdict FROM yingd.selection_calib_pairs
                   WHERE verdict IS NOT NULL AND market_img_url IS NOT NULL AND own_img_url IS NOT NULL""")
    rows=cur.fetchall()
c.close()
model=Dinov2Model.from_pretrained("facebook/dinov2-base").eval()
proc=AutoImageProcessor.from_pretrained("facebook/dinov2-base")
def feat(url,tag):
    k=hashlib.md5((tag+url).encode()).hexdigest()[:16]
    p=f"{CACHE}/{k}.npy"
    if os.path.exists(p): return np.load(p)
    im=cc.fetch(url)
    with torch.no_grad():
        x=proc(images=[im.resize((256,256))],return_tensors="pt")["pixel_values"]
        f=model(x).last_hidden_state[:,1:,:].mean(dim=1)
        f=(f/f.norm(p=2,dim=-1,keepdim=True)).numpy()[0].astype("float32")
    np.save(p,f); return f
A=[];B=[];y=[];t0=time.time()
for i,r in enumerate(rows):
    try:
        A.append(feat(r["market_img_url"],"a"));B.append(feat(r["own_img_url"],"b"))
        y.append(1 if r["verdict"]=="same" else 0)
    except: pass
    if (i+1)%300==0: print(f"  {i+1} {time.time()-t0:.0f}s",flush=True)
A=np.array(A);B=np.array(B);y=np.array(y)
np.savez(f"{CACHE}/pairs.npz",A=A,B=B,y=y)
print(f"存盘 {len(y)} 对 → {CACHE}/pairs.npz")
