# -*- coding: utf-8 -*-
"""去色通道评估（我店线，1131 对中可评的 511 对）：彩色 vs 灰度，整体与跨色子集。"""
import csv, os, numpy as np
from sklearn.metrics import roc_auc_score
def load(p): return {r['pair_key']: r for r in csv.DictReader(open(p, encoding='utf-8'))}
gap = {r['key']: r for r in csv.DictReader(open('p2_work/gap_own.csv', encoding='utf-8'))}
V = {'v4 彩色': ('p2_work/p2_pairs.csv', 'g'), 'v4 灰度': ('p2_work_gray/p2_pairs.csv', 'g'),
     '原始 彩色': ('p2_work_base/p2_pairs.csv', 'g'), '原始 灰度': ('p2_work_base_gray/p2_pairs.csv', 'g')}
D = {}
for nm, (p, c) in V.items():
    if not os.path.exists(p):
        continue
    d = load(p); ks = [k for k in d if k in gap and (k in load('p2_work/p2_pairs.csv'))]
    ks = sorted(set(ks) & set(load('p2_work/p2_pairs.csv')))
    D[nm] = (np.array([int(d[k]['verdict']) for k in ks]), np.array([float(d[k][c]) for k in ks]),
             np.array([float(gap[k]['c']) for k in ks]), ks)
base_ks = set(D['v4 彩色'][3])
print("同款对按颜色相似度划分：同色(颜色余弦≥0.9) / 跨色(<0.9)；阈值取各自模型误判率 3%")
for nm, (y, s, c, ks) in D.items():
    m = np.array([k in base_ks for k in ks]); y, s, c = y[m], s[m], c[m]
    t = np.quantile(s[y == 0], 0.97)
    same, cross = c >= 0.9, c < 0.9
    rec = lambda mm: 100 * (s[(y == 1) & mm] >= t).mean()
    print(f"{nm:10s} AUC {roc_auc_score(y, s):.4f} | 召回 全部 {rec(np.ones(len(y), bool)):.1f}%  同色 {rec(same):.1f}%(n={int(((y==1)&same).sum())})  跨色 {rec(cross):.1f}%(n={int(((y==1)&cross).sum())})")
print("\n线上 v4：若直接降低判定线（以人工判定里的不同款对计误判率）")
y, s = D['v4 彩色'][0], D['v4 彩色'][1]
for t in (0.77, 0.70, 0.65, 0.60, 0.56, 0.50):
    print(f"  阈值 {t:.2f}: 召回 {100*(s[y==1]>=t).mean():.1f}%  误判 {100*(s[y==0]>=t).mean():.1f}%")
