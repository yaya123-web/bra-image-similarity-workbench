# -*- coding: utf-8 -*-
"""DINOv3 ViT-L/16 vs DINOv2-base 金标准对撞 + CPU速度实测。

同域铁律：查询侧和库图侧都用同一个模型、同一预处理。
"""
from __future__ import annotations
import os,sys,random,time
os.environ["HF_HUB_OFFLINE"]="1"
sys.path.insert(0,".")
import numpy as np,torch,pymysql,yaml
from PIL import Image
from transformers import AutoModel,AutoImageProcessor
import calib_cradio as cc

V3="C:/Users/HZ/.cache/modelscope/models/facebook--dinov3-vitl16-pretrain-lvd1689m/snapshots/master"
model=AutoModel.from_pretrained(V3).eval()
proc=AutoImageProcessor.from_pretrained(V3)

cfg=yaml.safe_load(open("config.yaml",encoding="utf-8"))["mysql"]
c=pymysql.connect(host=cfg["host"],port=int(cfg.get("port",3306)),user=cfg["user"],password=cfg["password"],charset="utf8mb4",cursorclass=pymysql.cursors.DictCursor)
with c.cursor() as cur:
    cur.execute("""SELECT market_img_url,own_img_url,verdict FROM yingd.selection_calib_pairs
                   WHERE verdict IS NOT NULL AND market_img_url IS NOT NULL AND own_img_url IS NOT NULL""")
    rows=cur.fetchall()
c.close()
random.seed(42);random.shuffle(rows);rows=rows[:80]
y=np.array([1 if r["verdict"]=="same" else 0 for r in rows])

def enc(im):
    with torch.no_grad():
        x=proc(images=[im.convert("RGB")],return_tensors="pt")["pixel_values"]
        out=model(pixel_values=x)
        # CLS token + patch tokens 平均（文档/官方推荐的检索特征）
        f=out.last_hidden_state[0]
        cls=f[0]
        patches=f[5:].mean(dim=0)   # 跳过4个register tokens
        v=cls+patches
        return (v/v.norm(p=2,dim=-1,keepdim=True)).numpy().astype("float32")

def auc(s,yy):
    p=[a for a,l in zip(s,yy) if l==1];n=[a for a,l in zip(s,yy) if l==0]
    return sum(1 for a in p for b in n if a>b)/max(1,len(p)*len(n))

# 速度实测
t0=time.time()
test=cc.fetch(rows[0]["market_img_url"])
enc(test)
t1=time.time()
print(f"CPU单张推理 {t1-t0:.2f}s → 全库19119张约 {(t1-t0)*19119/60:.0f} 分钟",flush=True)

s=[]
for i,r in enumerate(rows):
    try:
        s.append(float(enc(cc.fetch(r["market_img_url"]))@enc(cc.fetch(r["own_img_url"]))))
    except Exception as e:
        if i<2: print("ERR",type(e).__name__,str(e)[:80],flush=True)
yy=y[:len(s)]
print(f"样本 {len(yy)}：同款{yy.sum()} 不同款{(yy==0).sum()}")
print(f"DINOv3-L/16 AUC={auc(s,yy):.4f}")
if len(s):
    print(f"  同款均分 {np.mean([a for a,l in zip(s,yy) if l==1]):.4f} 不同款均分 {np.mean([a for a,l in zip(s,yy) if l==0]):.4f}")
