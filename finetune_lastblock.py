# -*- coding: utf-8 -*-
"""CPU 微调：冻结前 2/3，只训最后 4 个 block + 归一化层（对比学习）。

背景
----
零样本（DINOv3 整图 + patch 融合）在 1063 对人工判定上 AUC ≈ 0.83。
运营要 95%。按方案 P1：用标注做度量学习微调。没 GPU，所以只训最后几段，
前 2/3 冻结（不参与反向传播），CPU 上能跑。

做法
----
- 正负样本：yingd.selection_calib_pairs 的 verdict（same=1 / diff=0）
- 每对：market 图 vs own 图 → 各自过模型 → CLS+patch 均值 → L2 归一化 → 余弦
- 损失：BCEWithLogits(scale * cos, label)，scale 可学
- 只解冻 model.model.layer[-4:] 与 model.norm
- 80/20 随机切分，报告训前/训后 AUC

用法
----
    python finetune_lastblock.py --epochs 2 --batch 32 --k 4 --limit 0
    # --limit 200 小样本先验证脚本能跑
"""
from __future__ import annotations

import argparse
import csv
import io
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

sys.path.insert(0, ".")
import patch_match as PM  # noqa: E402

BASE = Path(__file__).resolve().parent
MODEL_DIR = r"C:\Users\HZ\.cache\modelscope\models\facebook--dinov3-vitl16-pretrain-lvd1689m\snapshots\master"
N_REGISTER = 4


def load_pairs(limit: int = 0):
    """全部人工判定对（库里的），拿不到再退回 p0_pairs.csv 抽样。"""
    rows = []
    try:
        import pymysql
        import server as S
        my = S.CFG["mysql"]
        c = pymysql.connect(host=my["host"], port=int(my.get("port", 3306)), user=my["user"],
                            password=my["password"], charset="utf8mb4",
                            cursorclass=pymysql.cursors.DictCursor)
        with c.cursor() as cur:
            cur.execute("""SELECT market_img_url AS a, own_img_url AS b, verdict
                           FROM yingd.selection_calib_pairs
                           WHERE verdict IS NOT NULL AND market_img_url IS NOT NULL
                             AND own_img_url IS NOT NULL""")
            rows = [{"a": r["a"], "b": r["b"], "y": 1.0 if r["verdict"] == "same" else 0.0}
                    for r in cur.fetchall()]
        c.close()
    except Exception as e:
        print("DB 取对失败，退回 csv:", e, flush=True)
    if not rows:
        for r in csv.DictReader(open(BASE / "p0_pairs.csv", encoding="utf-8")):
            rows.append({"a": r["a"], "b": r["b"],
                         "y": 1.0 if r["verdict"] == "same" else 0.0})
    if limit:
        rows = rows[:limit]
    return rows


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_img(url: str):
    """存 uint8 (224,224,3) 省内存：1628 张 float32 要 1GB，uint8 只需 245MB。"""
    b = PM.fetch_image(url)
    if not b:
        return None
    try:
        im = Image.open(io.BytesIO(b)).convert("RGB").resize((224, 224))
        return np.asarray(im, dtype=np.uint8)
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--temp", type=float, default=0.07)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-6)
    ap.add_argument("--k", type=int, default=4, help="解冻最后 k 个 block")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = load_pairs(args.limit)
    print(f"样本对 {len(rows)}", flush=True)

    # 收集图片张量（去重）
    cache: dict[str, torch.Tensor | None] = {}
    urls = sorted({r["a"] for r in rows} | {r["b"] for r in rows})
    t0 = time.time()
    for i, u in enumerate(urls, 1):
        cache[u] = load_img(u)
        if i % 200 == 0:
            print(f"  取图 {i}/{len(urls)}  {time.time()-t0:.0f}s", flush=True)
    ok = {k: v for k, v in cache.items() if v is not None}
    rows = [r for r in rows if r["a"] in ok and r["b"] in ok]
    print(f"有效对 {len(rows)} / 图 {len(ok)}  取图 {time.time()-t0:.0f}s", flush=True)

    from transformers import AutoModel
    model = AutoModel.from_pretrained(MODEL_DIR).eval()
    for p in model.parameters():
        p.requires_grad = False
    # 只解冻最后 k 个 block + 最终 norm
    for blk in model.model.layer[-args.k:]:
        for p in blk.parameters():
            p.requires_grad = True
    for p in model.norm.parameters():
        p.requires_grad = True
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"可训练参数 {trainable/1e6:.1f}M / {sum(p.numel() for p in model.parameters())/1e6:.1f}M", flush=True)

    temp = nn.Parameter(torch.tensor(float(args.temp)))   # 可学温度（InfoNCE）

    def embed(arrs):
        x = torch.stack([torch.from_numpy(a).permute(2, 0, 1).float() / 255.0 for a in arrs])
        x = (x - MEAN) / STD
        out = model(pixel_values=x)
        h = out.last_hidden_state
        feat = h[:, 0, :] + h[:, 1 + N_REGISTER:, :].mean(dim=1)
        return nn.functional.normalize(feat, dim=-1)

    random.seed(args.seed)
    idx = list(range(len(rows)))
    random.shuffle(idx)
    cut = int(len(idx) * 0.8)
    tr, te = idx[:cut], idx[cut:]

    def cos_of(r):
        with torch.no_grad():
            fa = embed([ok[r["a"]]])
            fb = embed([ok[r["b"]]])
            return float((fa * fb).sum())

    def eval_auc(sub):
        ys, ss = [], []
        for r in sub:
            ys.append(r["y"])
            ss.append(cos_of(r))
        y, s = np.array(ys), np.array(ss)
        order = np.argsort(s); ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
        pos, neg = y.sum(), len(y) - y.sum()
        return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))

    a0 = eval_auc([rows[i] for i in te])
    print(f"训前（留出20%）AUC = {a0:.4f}", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad]
                            + [temp], lr=args.lr)
    best_auc, best_path = a0, None
    for ep in range(args.epochs):
        random.shuffle(tr)
        tot = 0.0; n = 0
        for s0 in range(0, len(tr) - args.batch + 1, args.batch):
            batch = [rows[i] for i in tr[s0:s0 + args.batch]]
            fa = embed([ok[r["a"]] for r in batch])
            fb = embed([ok[r["b"]] for r in batch])
            B = len(batch)
            logits = (fa @ fb.T) / temp
            lab = torch.arange(B)
            # 同 URL 的不能当负样本（同一款多次出现会造成假负样本）
            same = torch.zeros(B, B, dtype=torch.bool)
            for i in range(B):
                for j in range(B):
                    if batch[i]["a"] == batch[j]["a"] or batch[i]["b"] == batch[j]["b"]:
                        same[i, j] = True
            same.fill_diagonal_(False)
            logits_m = logits.masked_fill(same, -1e9)
            logits_t = logits.T.masked_fill(same.T, -1e9)
            loss = 0.5 * (nn.functional.cross_entropy(logits_m, lab)
                          + nn.functional.cross_entropy(logits_t, lab))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.detach()); n += 1
            if n % 10 == 0:
                print(f"  ep{ep+1} step {n} loss {tot/n:.4f} temp {float(temp):.3f}", flush=True)
        model.eval()
        a1 = eval_auc([rows[i] for i in te])
        print(f"epoch {ep+1} 平均 loss {tot/max(1,n):.4f} | 验证 AUC {a1:.4f}", flush=True)
        if a1 > best_auc:
            best_auc = a1
            best_path = BASE / "finetuned_lastblock_best.pt"
            torch.save({"state": model.state_dict()}, best_path)
            print(f"  NEW BEST {a1:.4f} -> {best_path.name}", flush=True)
            if a1 >= 0.97:
                print("  已达 0.97 目标，提前停止", flush=True); break
    print(f"训前 {a0:.4f} -> 最佳验证 {best_auc:.4f}")
    print("最佳权重:", best_path)


if __name__ == "__main__":
    main()
