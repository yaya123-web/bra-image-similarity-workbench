# -*- coding: utf-8 -*-
"""B方案：DINOv2 patch 分区特征，验证「同款不同拍法」能否更好识别。

思路（学淘宝局部特征）：
  整图 patch-mean 会把模特/文字混进来。改成把 16x16 patch 网格按空间分成
  上/中/下三带（或 3x3 九宫格），每带单独 L2 归一化；比对时用「对应带余弦
  相似度的加权和」——局部工艺（杯型/肩带）不被整体布局稀释。

对撞：整图 patch-mean vs 分区 patch，用金标准 70+ 条算 AUC。
"""
from __future__ import annotations
import os, sys
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, ".")
import numpy as np, torch, yaml, pymysql
from PIL import Image
from transformers import AutoImageProcessor, Dinov2Model
import calib_cradio as cc

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))["mysql"]
c = pymysql.connect(host=cfg["host"], port=int(cfg.get("port", 3306)),
                    user=cfg["user"], password=cfg["password"], charset="utf8mb4",
                    cursorclass=pymysql.cursors.DictCursor)
with c.cursor() as cur:
    cur.execute("""SELECT market_img_url,own_img_url,verdict FROM yingd.selection_calib_pairs
                   WHERE verdict IS NOT NULL AND market_img_url IS NOT NULL AND own_img_url IS NOT NULL""")
    rows = cur.fetchall()
c.close()
import random; random.seed(42)
random.shuffle(rows)
rows = rows[:80]
y = np.array([1 if r["verdict"]=="same" else 0 for r in rows])
print(f"样本 {len(rows)}：同款{y.sum()} 不同款{(y==0).sum()}")

model = Dinov2Model.from_pretrained("facebook/dinov2-base").eval()
proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")

def patches(im):
    """返回 (N=256, D=768) patch 特征，L2 归一化。"""
    with torch.no_grad():
        x = proc(images=[im.resize((256,256))], return_tensors="pt")["pixel_values"]
        f = model(x).last_hidden_state[0, 1:, :]   # 256 patches (16x16)
    return torch.nn.functional.normalize(f, p=2, dim=-1).numpy().astype("float32")

def zone_feats(p):
    """3 带（上中下）：每带 patch-mean 后 L2。"""
    g = p.reshape(16, 16, -1)
    zones = [g[0:6].reshape(-1,768).mean(0), g[5:11].reshape(-1,768).mean(0), g[10:16].reshape(-1,768).mean(0)]
    return [z/np.linalg.norm(z) for z in zones]

def auc(s, yy):
    pos=[a for a,l in zip(s,yy) if l==1]; neg=[a for a,l in zip(s,yy) if l==0]
    return sum(1 for a in pos for b in neg if a>b)/max(1,len(pos)*len(neg))

s_global, s_zone = [], []
for i, r in enumerate(rows):
    try:
        pm = patches(cc.fetch(r["market_img_url"]))
        po = patches(cc.fetch(r["own_img_url"]))
    except Exception:
        continue
    s_global.append(float(pm.mean(0) @ po.mean(0) / (np.linalg.norm(pm.mean(0))*np.linalg.norm(po.mean(0)))))
    zm, zo = zone_feats(pm), zone_feats(po)
    zs = [float(a@b) for a,b in zip(zm,zo)]
    s_zone.append(sum(zs)/len(zs))
    if (i+1)%20==0: print("  ",i+1)

yy = y[:len(s_global)]
print(f"整图patch-mean : AUC={auc(s_global,yy):.4f}")
print(f"3带分区patch   : AUC={auc(s_zone,yy):.4f}")
