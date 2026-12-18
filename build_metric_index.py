# -*- coding: utf-8 -*-
"""生成度量学习投影后的新索引（不动原索引，可随时切回）。

投影层把 768 维 DINOv2 向量映射到 256 维「同款感知」空间，
阈值需从 0.94/0.80 改为投影后重新标定的值。
"""
from __future__ import annotations
import os,sys,json,numpy as np,torch,shutil
os.environ["HF_HUB_OFFLINE"]="1"
sys.path.insert(0,".")
from train_metric import Proj

src="image_index"
dst="image_index_metric"
os.makedirs(dst,exist_ok=True)
V=np.load(f"{src}/vectors.npy").astype(np.float32)
ck=torch.load("models/metric_proj.pt",weights_only=False)
net=Proj(); net.load_state_dict(ck["state"]); net.eval()
with torch.no_grad():
    P=net(torch.tensor(V)).numpy().astype("float32")
np.save(f"{dst}/vectors.npy",P)
for f in ["keys.json","photo_type.npy","color.npy","meta.json"]:
    p=f"{src}/{f}"
    if os.path.exists(p): shutil.copy(p,f"{dst}/{f}")
meta=json.load(open(f"{dst}/meta.json",encoding="utf-8")) if os.path.exists(f"{dst}/meta.json") else {}
meta["version"]="dinov2-metric-20261212"
meta["base_version"]=meta.get("version","dinov2-pm-20261209")
meta["projection"]="metric_256d"
meta["projection_best_auc"]=float(ck["best_auc"])
meta["threshold_same"]=0.925
meta["threshold_similar"]=0.80
meta["note"]="度量学习投影索引；同款阈值需重标定为0.925（非原0.94）"
json.dump(meta,open(f"{dst}/meta.json","w",encoding="utf-8"),ensure_ascii=False,indent=2)
print(f"已生成 {dst}: {P.shape}, version={meta['version']}")
