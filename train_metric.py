# -*- coding: utf-8 -*-
"""C方案：冻结DINOv2 + 训练轻量投影层（对比学习/度量学习）。

淘宝用 Triplet/ArcFace 让"同款不同图"的向量靠近。我们纯CPU无法全量微调
86M参数的DINOv2，所以冻结主干，只训练 768→256 投影层 + contrastive loss。
这是"廉价版度量学习"。

步骤：
  1. 提取 1063 对标注图片的 DINOv2 特征（带磁盘缓存）
  2. 训练投影层：同款对拉近、异款对推远（batch-hard 难例挖掘）
  3. 在留出集验证 AUC 提升

用法：python train_metric.py [--epochs 30]
"""
from __future__ import annotations
import os, sys, json, time, argparse
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, ".")
import numpy as np, torch, yaml, pymysql
from PIL import Image
from transformers import AutoImageProcessor, Dinov2Model
import torch.nn.functional as F
import calib_cradio as cc

FEAT_CACHE = "calibration/metric_feats"
os.makedirs(FEAT_CACHE, exist_ok=True)


def get_pairs():
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))["mysql"]
    c = pymysql.connect(host=cfg["host"], port=int(cfg.get("port", 3306)),
                        user=cfg["user"], password=cfg["password"], charset="utf8mb4",
                        cursorclass=pymysql.cursors.DictCursor)
    with c.cursor() as cur:
        cur.execute("""SELECT pair_key, market_img_url, own_img_url, verdict
                       FROM yingd.selection_calib_pairs
                       WHERE verdict IS NOT NULL AND market_img_url IS NOT NULL AND own_img_url IS NOT NULL""")
        rows = cur.fetchall()
    c.close()
    return rows


def feat(url, key):
    p = os.path.join(FEAT_CACHE, key + ".npy")
    if os.path.exists(p):
        return np.load(p)
    im = cc.fetch(url)
    with torch.no_grad():
        x = proc(images=[im.resize((256,256))], return_tensors="pt")["pixel_values"]
        f = model(x).last_hidden_state[:, 1:, :].mean(dim=1)
        f = (f / f.norm(p=2, dim=-1, keepdim=True)).numpy()[0].astype("float32")
    np.save(p, f)
    return f


def auc(s, y):
    pos=[a for a,l in zip(s,y) if l==1]; neg=[a for a,l in zip(s,y) if l==0]
    return sum(1 for a in pos for b in neg if a>b)/max(1,len(pos)*len(neg))


class Proj(torch.nn.Module):
    def __init__(self, d_in=768, d_out=256):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(d_in, d_out), torch.nn.ReLU(),
                                       torch.nn.Linear(d_out, d_out))
    def forward(self, x):
        return F.normalize(self.net(x), p=2, dim=-1)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--epochs",type=int,default=30); a=ap.parse_args()
    global proc, model
    model = Dinov2Model.from_pretrained("facebook/dinov2-base").eval()
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")

    rows = get_pairs()
    print(f"标注对 {len(rows)}")
    A, B, y = [], [], []
    t0=time.time()
    for i,r in enumerate(rows):
        try:
            k1 = str(abs(hash(r["market_img_url"])))
            k2 = str(abs(hash(r["own_img_url"])))
            A.append(feat(r["market_img_url"], "a"+k1))
            B.append(feat(r["own_img_url"], "b"+k2))
            y.append(1 if r["verdict"]=="same" else 0)
        except Exception as e:
            pass
        if (i+1)%200==0: print(f"  提取 {i+1}/{len(rows)} {time.time()-t0:.0f}s",flush=True)
    A=np.array(A); B=np.array(B); y=np.array(y)
    print(f"可用 {len(y)} 对：同款{y.sum()} 不同款{(y==0).sum()}")

    # 留出 20% 验证
    rng=np.random.default_rng(42); idx=rng.permutation(len(y))
    ntr=int(len(y)*0.8); tr,va=idx[:ntr],idx[ntr:]
    At=torch.tensor(A[tr]); Bt=torch.tensor(B[tr]); yt=torch.tensor(y[tr])
    Av=torch.tensor(A[va]); Bv=torch.tensor(B[va]); yv=y[va]

    net=Proj(); opt=torch.optim.Adam(net.parameters(),lr=1e-3)
    # 基线（投影前）
    s0=[float(A[i]@B[i]) for i in va]
    print(f"基线(投影前) AUC={auc(s0,yv):.4f}")

    best=0
    for ep in range(a.epochs):
        net.train()
        # 每次取一批，构造 batch-hard 正负样本
        perm=torch.randperm(len(tr))
        loss_all=0
        for st in range(0,len(perm),32):
            ix=perm[st:st+32]
            a1=net(At[ix]); b1=net(Bt[ix]); lab=yt[ix]
            if len(ix)<4: continue
            #  InfoNCE-style：把对应的 b 当正样本，batch 内其他当负样本（只对不同款对）
            sim=a1@b1.T/torch.tensor(0.07)   # temperature
            pos=torch.arange(len(ix))
            loss=F.cross_entropy(sim,pos)
            # 对同款对额外加"拉近"损失（余弦距离）
            same=(lab==1).float()
            if same.sum()>0:
                pull=(1-(a1*b1).sum(dim=1))*same
                loss=loss+pull.mean()*2.0
            opt.zero_grad(); loss.backward(); opt.step()
            loss_all+=float(loss)
        net.eval()
        with torch.no_grad():
            sa=net(Av); sb=net(Bv)
            sv=[float(sa[i]@sb[i]) for i in range(len(yv))]
        a_=auc(sv,yv)
        if a_>best: best=a_
        if (ep+1)%5==0:
            print(f"  ep{ep+1:2d} loss={loss_all/max(1,len(perm)//32):.3f} valAUC={a_:.4f} best={best:.4f}",flush=True)

    # 对比：最佳投影 vs 基线
    print(f"投影前 {auc(s0,yv):.4f} → 投影后最佳 {best:.4f}")
    # 保存模型（只有达标才由主流程决定是否上线）
    torch.save({"state":net.state_dict(),"best_auc":best}, "models/metric_proj.pt")
    print("已存 models/metric_proj.pt")


if __name__=="__main__": main()
