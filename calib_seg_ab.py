# -*- coding: utf-8 -*-
"""A方案对撞：原图 vs 人体解析裁切图，检索同款的能力变化。

用金标准里 already 判过 same 的配对做验证：
  - 市场图（可能是营销大图）→ 裁切 → 与它配对的我店图算分
  - 看裁切前后的分差：同款分应该更高、不同款分应该更低
"""
from __future__ import annotations
import os, sys
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, ".")
import numpy as np, yaml, pymysql, torch
from PIL import Image
from transformers import AutoImageProcessor, Dinov2Model
import calib_cradio as cc
from seg_parse import parse, crop_chest

# 取金标准里「市场图是营销大图（>=600px）」的配对
cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))["mysql"]
c = pymysql.connect(host=cfg["host"], port=int(cfg.get("port", 3306)),
                    user=cfg["user"], password=cfg["password"], charset="utf8mb4",
                    cursorclass=pymysql.cursors.DictCursor)
with c.cursor() as cur:
    cur.execute("""SELECT market_img_url, own_img_url, verdict FROM yingd.selection_calib_pairs
                   WHERE verdict IS NOT NULL AND market_img_url IS NOT NULL AND own_img_url IS NOT NULL""")
    rows = cur.fetchall()
c.close()

# 抽样：同款不同款各一半，挑大图（营销图特征明显）
import random
random.seed(42)
same = [r for r in rows if r["verdict"] == "same"]
diff = [r for r in rows if r["verdict"] == "diff"]
pairs = random.sample(same, 12) + random.sample(diff, 12)
y = [1] * 12 + [0] * 12
print(f"样本 {len(pairs)}：同款12 不同款12")

# 下载 + 裁切
imgs = []
for i, r in enumerate(pairs):
    try:
        m = cc.fetch(r["market_img_url"])
        o = cc.fetch(r["own_img_url"])
        if max(m.size) < 600:   # 只测营销大图
            imgs.append(None); continue
        mask = parse(m)
        mc = crop_chest(m, mask)
        imgs.append((m, mc, o))
    except Exception as e:
        print("  跳过", i, str(e)[:40])
        imgs.append(None)
valid = [(pairs[i], imgs[i], y[i]) for i in range(len(pairs)) if imgs[i]]
print(f"有效大图样本 {len(valid)}")

model = Dinov2Model.from_pretrained("facebook/dinov2-base").eval()
proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")

def enc(im):
    with torch.no_grad():
        x = proc(images=[im.resize((256,256))], return_tensors="pt")["pixel_values"]
        f = model(x).last_hidden_state[:, 1:, :].mean(dim=1)
        return (f / f.norm(p=2, dim=-1, keepdim=True)).numpy()[0].astype("float32")

def auc(s, yy):
    p = [a for a,l in zip(s,yy) if l==1]; n=[a for a,l in zip(s,yy) if l==0]
    if not p or not n: return 0
    return sum(1 for a in p for b in n if a>b)/max(1,len(p)*len(n))

s_orig, s_crop = [], []
yy = []
for r, (m, mc, o), lab in valid:
    vo = enc(o)
    s_orig.append(float(enc(m) @ vo))
    s_crop.append(float(enc(mc) @ vo))
    yy.append(lab)
if s_orig:
    print(f"原图   AUC={auc(s_orig,yy):.4f} 同款均分={np.mean([s for s,l in zip(s_orig,yy) if l==1]):.4f} 不同款均分={np.mean([s for s,l in zip(s_orig,yy) if l==0]):.4f}")
    print(f"裁切后 AUC={auc(s_crop,yy):.4f} 同款均分={np.mean([s for s,l in zip(s_crop,yy) if l==1]):.4f} 不同款均分={np.mean([s for s,l in zip(s_crop,yy) if l==0]):.4f}")
