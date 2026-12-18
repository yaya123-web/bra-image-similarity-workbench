# -*- coding: utf-8 -*-
"""C方案稳定性验证：多次随机划分，确认度量学习投影确实提升（非运气）。"""
from __future__ import annotations
import os,sys,numpy as np,torch,torch.nn.functional as F
os.environ["HF_HUB_OFFLINE"]="1"
sys.path.insert(0,".")
from train_metric import Proj, auc

A=np.load("calibration/metric_feats/placeholder.npy") if False else None
import glob
fa=sorted(glob.glob("calibration/metric_feats/a*.npy")); fb=sorted(glob.glob("calibration/metric_feats/b*.npy"))
# 用训练时的顺序重建（按 pair_key 顺序）——直接读缓存目录顺序可能不一致，
# 所以从 train_metric 重新拿标签顺序
import numpy as np
z=np.load("calibration/metric_stable/pairs.npz")
A=z["A"].astype(np.float32); B=z["B"].astype(np.float32); y=z["y"]
print(f"缓存 {len(y)} 对")

ck=torch.load("models/metric_proj.pt",weights_only=False)
net=Proj(); net.load_state_dict(ck["state"]); net.eval()
with torch.no_grad():
    PA=net(torch.tensor(A)).numpy(); PB=net(torch.tensor(B)).numpy()
s_proj=[float(PA[i]@PB[i]) for i in range(len(y))]
s_base=[float(A[i]@B[i]) for i in range(len(y))]
for seed in [1,7,42,100,2026]:
    rng=np.random.default_rng(seed); idx=rng.permutation(len(y)); va=idx[-int(len(y)*0.2):]
    print(f"  seed{seed:<5} 投影前 {auc([s_base[i] for i in va],y[va]):.4f} → 投影后 {auc([s_proj[i] for i in va],y[va]):.4f}")
