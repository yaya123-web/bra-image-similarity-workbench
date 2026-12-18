# -*- coding: utf-8 -*-
"""方案B第三步：生成 DINOv3 投影索引（1024→256），供双轨裁判用。

前置：build_index_dinov3.py 建库完成 + train_metric_v3.py 训练出投影层。
输出：image_index_dinov3_metric/（256维投影向量 + keys + meta）
"""
from __future__ import annotations
import os,sys,json,shutil
os.environ["HF_HUB_OFFLINE"]="1"
sys.path.insert(0,".")
import numpy as np,torch
from train_metric_v3 import Proj

src="image_index_dinov3"
dst="image_index_dinov3_metric"
os.makedirs(dst,exist_ok=True)
V=np.load(f"{src}/vectors.npy").astype("float32")
ck=torch.load("models/metric_proj_v3.pt",weights_only=False)
net=Proj();net.load_state_dict(ck["state"]);net.eval()
with torch.no_grad():
    P=net(torch.tensor(V)).numpy().astype("float32")
np.save(f"{dst}/vectors.npy",P)
for f in ["keys.json","photo_type.npy","color.npy","texture.npy","texture.meta.json"]:
    p=f"{src}/{f}"
    if os.path.exists(p): shutil.copy(p,f"{dst}/{f}")
meta=json.load(open(f"{src}/meta.json",encoding="utf-8"))
meta["version"]="dinov3-l16-metric-"+meta.get("version","")
meta["dim"]=int(P.shape[1]);meta["zone_dim"]=int(P.shape[1])
meta["base_version"]=meta.get("version","")
meta["projection"]="metric_v3_256d"
meta["projection_best_auc"]=float(ck["best_auc"])
meta["threshold_same"]=0.925
meta["note"]="DINOv3投影索引；同款阈值需按投影分数重标定"
json.dump(meta,open(f"{dst}/meta.json","w",encoding="utf-8"),ensure_ascii=False,indent=2)
print(f"已生成 {dst}: {P.shape}, best_auc={ck['best_auc']:.4f}")
