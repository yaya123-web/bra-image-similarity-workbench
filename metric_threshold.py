# -*- coding: utf-8 -*-
"""C方案上线前：用投影后分数重定阈值 + 全库投影成本评估。"""
from __future__ import annotations
import os,sys,numpy as np,torch
os.environ["HF_HUB_OFFLINE"]="1"
sys.path.insert(0,".")
from train_metric import Proj
import json

z=np.load("calibration/metric_stable/pairs.npz")
A=z["A"].astype(np.float32); B=z["B"].astype(np.float32); y=z["y"]
ck=torch.load("models/metric_proj.pt",weights_only=False)
net=Proj(); net.load_state_dict(ck["state"]); net.eval()
with torch.no_grad():
    PA=net(torch.tensor(A)).numpy(); PB=net(torch.tensor(B)).numpy()
s=[float(PA[i]@PB[i]) for i in range(len(y))]

def metrics(thr):
    pred=np.array([x>=thr for x in s])
    tp=int((pred&(y==1)).sum()); fp=int((pred&(y==0)).sum())
    fn=int((~pred&(y==1)).sum()); tn=int((~pred&(y==0)).sum())
    prec=tp/max(1,tp+fp); rec=tp/max(1,tp+fn); acc=(tp+tn)/len(y)
    return acc,prec,rec

print("=== 投影后分数阈值曲线 ===")
best=None
for t in np.arange(0.2,0.95,0.025):
    acc,prec,rec=metrics(t)
    if best is None or acc>best[1]: best=(t,acc,prec,rec)
    if abs(t*40)%4==0:
        print(f"  t={t:.3f} acc={acc:.3f} prec={prec:.3f} rec={rec:.3f}")
print(f"最优 t={best[0]:.3f} acc={best[1]:.3f} prec={best[2]:.3f} rec={best[3]:.3f}")

# 全库投影成本（只测速，不实际写）
V=np.load("image_index/vectors.npy").astype("float32")
print(f"全库 {len(V)} 向量，维度 {V.shape[1]}")
import time
t0=time.time()
with torch.no_grad():
    _=net(torch.tensor(V[:2000]))
print(f"2000条投影耗时 {time.time()-t0:.2f}s → 全库约 {(time.time()-t0)*len(V)/2000:.0f}s")
