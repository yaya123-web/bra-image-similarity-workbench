# -*- coding: utf-8 -*-
"""集成两代裁判：V2投影分（领域特化）+ V3原始分（通用强特征）。

蒸馏只能逼近教师，无法超越。集成是真正可能超过单模型的方向。
用同一批1063对，多划分验证加权融合。
"""
from __future__ import annotations
import numpy as np,torch
from train_migrate_v2_to_v3 import Proj,auc

z2=np.load("calibration/metric_stable/pairs.npz")
A2=z2["A"].astype("float32");B2=z2["B"].astype("float32");y=z2["y"]
z3=np.load("calibration/metric_v3_feats/pairs.npz")
A3=z3["A"].astype("float32");B3=z3["B"].astype("float32")

ck=torch.load("models/metric_proj.pt",weights_only=False)
teacher=Proj(768,256);teacher.load_state_dict(ck["state"]);teacher.eval()
with torch.no_grad():
    TA=teacher(torch.tensor(A2)).numpy();TB=teacher(torch.tensor(B2)).numpy()
s2=np.array([float(TA[i]@TB[i]) for i in range(len(y))])
s3=np.array([float(A3[i]@B3[i]) for i in range(len(y))])

def ranknorm(s):
    """转 rank 分位，消除两代分数尺度差异，才能加权。"""
    order=np.argsort(s);r=np.empty(len(s));r[order]=np.arange(len(s))/len(s)
    return r

r2=ranknorm(s2);r3=ranknorm(s3)

def best_thr(sc,lab):
    b=(0.5,0)
    for t in np.arange(0.5,0.999,0.01):
        pr=sc>=t;tp=int((pr&(lab==1)).sum());fp=int((pr&(lab==0)).sum())
        tn=int((~pr&(lab==0)).sum())
        acc=(tp+tn)/len(lab)
        if acc>b[1]:b=(float(t),acc)
    return b[0]

def evaluate(sc,lab,t):
    pr=sc>=t;tp=int((pr&(lab==1)).sum());fp=int((pr&(lab==0)).sum())
    fn=int((~pr&(lab==1)).sum());tn=int((~pr&(lab==0)).sum())
    return (tp+tn)/len(lab),tp/max(1,tp+fp),tp/max(1,tp+fn)

print("=== 集成权重搜索（rank融合，多划分平均acc）===",flush=True)
for w in [0.0,0.2,0.3,0.4,0.5,0.6,0.7,0.8,1.0]:
    sc=w*r2+(1-w)*r3   # w=1 纯V2，w=0 纯V3
    accs=[];aucs=[]
    for seed in [1,7,42,100,2026]:
        rng=np.random.default_rng(seed);ix=rng.permutation(len(y))
        tr=ix[:int(len(y)*.8)];va=ix[int(len(y)*.8):]
        accs.append(evaluate(sc[va],y[va],best_thr(sc[tr],y[tr]))[0])
        aucs.append(auc(sc[va],y[va]))
    print(f"  w(V2)={w:.1f} 平均acc={np.mean(accs):.4f} 平均AUC={np.mean(aucs):.4f}",flush=True)
