# -*- coding: utf-8 -*-
"""新模型对撞：SigLIP2-base vs DINOv2-base，用金标准 80 条算 AUC。

铁律（文档）：查询侧和库图侧必须用同一模型、同一预处理（同域比较）。
"""
from __future__ import annotations
import os,sys,random
os.environ["HF_HUB_OFFLINE"]="1"
sys.path.insert(0,".")
import numpy as np,torch,pymysql,yaml
from PIL import Image
from transformers import AutoImageProcessor,AutoModel,AutoTokenizer
import calib_cradio as cc

M="google/siglip2-base-patch16-224"
model=AutoModel.from_pretrained(M).eval()
proc=AutoImageProcessor.from_pretrained(M)

cfg=yaml.safe_load(open("config.yaml",encoding="utf-8"))["mysql"]
c=pymysql.connect(host=cfg["host"],port=int(cfg.get("port",3306)),user=cfg["user"],password=cfg["password"],charset="utf8mb4",cursorclass=pymysql.cursors.DictCursor)
with c.cursor() as cur:
    cur.execute("""SELECT market_img_url,own_img_url,verdict FROM yingd.selection_calib_pairs
                   WHERE verdict IS NOT NULL AND market_img_url IS NOT NULL AND own_img_url IS NOT NULL""")
    rows=cur.fetchall()
c.close()
random.seed(42);random.shuffle(rows);rows=rows[:80]
print("rows",len(rows),flush=True)
y=np.array([1 if r["verdict"]=="same" else 0 for r in rows])

def enc(im):
    with torch.no_grad():
        x=proc(images=[im.convert("RGB")],return_tensors="pt")["pixel_values"]
        out=model.get_image_features(pixel_values=x)
        f = out[0] if isinstance(out, tuple) else (out.pooler_output if hasattr(out,"pooler_output") else out.image_embeds)
        f = f.reshape(-1)
        return (f/f.norm(p=2,dim=-1,keepdim=True)).numpy().astype("float32")

def auc(s,yy):
    p=[a for a,l in zip(s,yy) if l==1];n=[a for a,l in zip(s,yy) if l==0]
    return sum(1 for a in p for b in n if a>b)/max(1,len(p)*len(n))

s=[]
for i,r in enumerate(rows):
    try:
        s.append(float(enc(cc.fetch(r["market_img_url"]))@enc(cc.fetch(r["own_img_url"]))))
    except Exception as e:
        if i < 3: print("ERR", type(e).__name__, str(e)[:120], flush=True)
yy=y[:len(s)]
print(f"样本 {len(yy)}：同款{yy.sum()} 不同款{(yy==0).sum()}")
print(f"SigLIP2-base AUC={auc(s,yy):.4f}")
print(f"  同款均分 {np.mean([a for a,l in zip(s,yy) if l==1]):.4f} 不同款均分 {np.mean([a for a,l in zip(s,yy) if l==0]):.4f}")
