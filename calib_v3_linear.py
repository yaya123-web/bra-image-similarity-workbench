# -*- coding: utf-8 -*-
"""DINOv3强特征 + 你的1063条判定 = 线性判别（不降维）。

既然非线性投影(1024→256)损失信息，改用逻辑回归直接在1024维特征上学
同款/不同款分界。这是"用你的数据特化DINOv3"的最小改动方式。
"""
from __future__ import annotations
import numpy as np, torch, json
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

z=np.load("calibration/metric_v3_feats/pairs.npz")
A=z["A"].astype("float32");B=z["B"].astype("float32");y=z["y"]
# 用 |A-B| 和 A*B 作为特征（配对交互），比单纯余弦更能表达"同款程度"
X=np.c_[A*B, np.abs(A-B)]
print("特征维度",X.shape)

def auc(sc,lab):
    p=[a for a,l in zip(sc,lab) if l==1];n=[a for a,l in zip(sc,lab) if l==0]
    return sum(1 for a in p for b in n if a>b)/max(1,len(p)*len(n))

from sklearn.model_selection import cross_val_score
for C in [0.01,0.1,1,10]:
    clf=LogisticRegression(C=C,max_iter=2000)
    sc=cross_val_score(clf,X,y,cv=5,scoring='roc_auc')
    print(f"  C={C}: CV AUC={sc.mean():.4f} ±{sc.std():.4f}")
