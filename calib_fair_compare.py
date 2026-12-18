# -*- coding: utf-8 -*-
"""公平对撞：同一批80条、同一编码方式，DINOv2-base vs DINOv3-L/16。"""
from __future__ import annotations
import os,sys,random
os.environ["HF_HUB_OFFLINE"]="1"
sys.path.insert(0,".")
import numpy as np,torch,pymysql,yaml
from transformers import AutoModel,AutoImageProcessor
import calib_cradio as cc

V2="facebook/dinov2-base"
V3="C:/Users/HZ/.cache/modelscope/models/facebook--dinov3-vitl16-pretrain-lvd1689m/snapshots/master"

cfg=yaml.safe_load(open("config.yaml",encoding="utf-8"))["mysql"]
c=pymysql.connect(host=cfg["host"],port=int(cfg.get("port",3306)),user=cfg["user"],password=cfg["password"],charset="utf8mb4",cursorclass=pymysql.cursors.DictCursor)
with c.cursor() as cur:
    cur.execute("""SELECT market_img_url,own_img_url,verdict FROM yingd.selection_calib_pairs
                   WHERE verdict IS NOT NULL AND market_img_url IS NOT NULL AND own_img_url IS NOT NULL""")
    rows=cur.fetchall()
c.close()
random.seed(42);random.shuffle(rows);rows=rows[:80]
y=np.array([1 if r["verdict"]=="same" else 0 for r in rows])

def make_encoder(name, with_cls):
    m=AutoModel.from_pretrained(name).eval()
    p=AutoImageProcessor.from_pretrained(name)
    def enc(im):
        with torch.no_grad():
            x=p(images=[im.convert("RGB")],return_tensors="pt")["pixel_values"]
            out=m(pixel_values=x).last_hidden_state[0]
            reg = 5 if "dinov3" in name.lower() else 1  # v3有4个register token
            feat = out[0] + out[reg:].mean(dim=0) if with_cls else out[reg:].mean(dim=0)
            return (feat/feat.norm(p=2,dim=-1,keepdim=True)).numpy().astype("float32")
    return enc

def auc(s,yy):
    pos=[a for a,l in zip(s,yy) if l==1];neg=[a for a,l in zip(s,yy) if l==0]
    return sum(1 for a in pos for b in neg if a>b)/max(1,len(pos)*len(neg))

imgs=[]
for r in rows:
    try: imgs.append((cc.fetch(r["market_img_url"]),cc.fetch(r["own_img_url"])))
    except: imgs.append((None,None))
yy=y[:len(imgs)]

for label,name,with_cls in [("DINOv2-base patch均值",V2,False),("DINOv2-base CLS+patch",V2,True),
                            ("DINOv3-L patch均值",V3,False),("DINOv3-L CLS+patch",V3,True)]:
    enc=make_encoder(name,with_cls)
    s=[]
    for m,o in imgs:
        if m is None: continue
        s.append(float(enc(m)@enc(o)))
    print(f"{label:26s} AUC={auc(s,yy):.4f}",flush=True)
