# -*- coding: utf-8 -*-
"""GPU 微调：DINOv3 ViT-L/16 对比学习（InfoNCE），产出可复用的权重。

与 CPU 版区别
-------------
- 设备 cuda（自动）；没卡报错退出
- 默认解冻全部 24 层（--k 24），可调小
- batch 64、epochs 8、早停 2 轮
- 模型优先用本地/已下缓存，没有则从 ModelScope 拉（HF 国内不稳）

用法
----
    python finetune_gpu.py --epochs 8 --batch 64 --k 24 --lr 1e-5
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

BASE = Path(__file__).resolve().parent
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
N_REGISTER = 4
MODEL_ID = "facebook/dinov3-vitl16-pretrain-lvd1689m"


def fetch(url: str, timeout: int = 20) -> bytes:
    import urllib.request
    from urllib.parse import quote
    if url.startswith("//"):
        url = "https:" + url
    req = urllib.request.Request(quote(url.strip(), safe=":/?&=%#+@!$'()*,;~"),
                                 headers={"User-Agent": "Mozilla/5.0",
                                          "Referer": "https://www.taobao.com/"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def load_pairs(path: Path, limit: int = 0):
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({"a": r["a"], "b": r["b"],
                         "y": 1.0 if r["label"] == "same" else 0.0})
    if limit:
        random.seed(0); random.shuffle(rows); rows = rows[:limit]
    return rows


def load_img(url: str):
    for _ in range(2):
        try:
            im = Image.open(io.BytesIO(fetch(url))).convert("RGB").resize((224, 224))
            return np.asarray(im, dtype=np.uint8)
        except Exception:
            time.sleep(0.2)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(BASE / "gpu_pairs.csv"))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--k", type=int, default=24, help="解冻最后 k 层（24=全模型）")
    ap.add_argument("--temp", type=float, default=0.07)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--device", default="auto", help="auto/cpu/gpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--init-ckpt", default="", help="续训：从已有微调权重开始（如 finetuned_gpu_best.pt）")
    ap.add_argument("--out", default="", help="最佳权重文件名（默认 finetuned_gpu_best.pt）")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    if args.device == "gpu" or (args.device == "auto" and torch.cuda.is_available()):
        if not torch.cuda.is_available():
            sys.exit("没有检测到 CUDA GPU，请确认驱动/镜像")
        device = torch.device("cuda")
        print("GPU:", torch.cuda.get_device_name(0), flush=True)
    else:
        device = torch.device("cpu")
        print("CPU:", os.cpu_count(), "cores", flush=True)

    rows = load_pairs(Path(args.data), args.limit)
    print(f"样本对 {len(rows)}", flush=True)

    # 图片缓存（uint8，省内存）
    urls = sorted({r["a"] for r in rows} | {r["b"] for r in rows})
    cache = {}
    t0 = time.time()
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = {ex.submit(load_img, u): u for u in urls}
        for i, fut in enumerate(futs, 1):
            cache[futs[fut]] = fut.result()
            if i % 400 == 0:
                print(f"  取图 {i}/{len(urls)} {time.time()-t0:.0f}s", flush=True)
    ok = {k: v for k, v in cache.items() if v is not None}
    rows = [r for r in rows if r["a"] in ok and r["b"] in ok]
    print(f"有效对 {len(rows)} / 图 {len(ok)}  取图 {time.time()-t0:.0f}s", flush=True)

    # 模型：本地路径 → ModelScope 下载 → HF id
    from transformers import AutoModel
    model_path = MODEL_ID
    local = Path.home() / ".cache" / "modelscope" / "models" / "facebook--dinov3-vitl16-pretrain-lvd1689m" / "snapshots" / "master"
    if local.exists():
        model_path = str(local)
    else:
        try:
            from modelscope import snapshot_download
            model_path = snapshot_download(MODEL_ID)
        except Exception as e:
            print("ModelScope 拉取失败，尝试 HF:", e, flush=True)
    model = AutoModel.from_pretrained(model_path).to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    # 兼容 transformers 4.56（model.layer）与 5.x（model.model.layer）
    _layers = getattr(model, "layer", None)
    if _layers is None:
        _layers = model.model.layer
    for blk in _layers[-args.k:]:
        for p in blk.parameters():
            p.requires_grad = True
    for p in model.norm.parameters():
        p.requires_grad = True
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"可训练 {trainable/1e6:.1f}M / {sum(p.numel() for p in model.parameters())/1e6:.1f}M", flush=True)

    if args.init_ckpt and Path(args.init_ckpt).exists():
        ck = torch.load(args.init_ckpt, map_location="cpu")
        st = ck.get("state", ck) if isinstance(ck, dict) else ck
        # 云端 4.56 存的 key 是 layer.X.*；本地 5.x 是 model.layer.X.*
        if st and not any(k.startswith("model.layer.") for k in list(st)[:50]):
            st = {(("model." + k) if k.startswith("layer.") else k): v for k, v in st.items()}
        ms = model.load_state_dict(st, strict=False)
        print(f"续训权重 {Path(args.init_ckpt).name}: missing={len(ms.missing_keys)} unexpected={len(ms.unexpected_keys)}", flush=True)

    temp = nn.Parameter(torch.tensor(float(args.temp), device=device))

    def embed(arrs):
        x = torch.stack([torch.from_numpy(a).permute(2, 0, 1).float() / 255.0 for a in arrs]).to(device)
        x = (x - MEAN.to(device)) / STD.to(device)
        out = model(pixel_values=x)
        h = out.last_hidden_state
        feat = h[:, 0, :] + h[:, 1 + N_REGISTER:, :].mean(dim=1)
        return nn.functional.normalize(feat, dim=-1)

    random.seed(args.seed)
    idx = list(range(len(rows))); random.shuffle(idx)
    cut = int(len(idx) * 0.8)
    tr, te = idx[:cut], idx[cut:]

    @torch.no_grad()
    def eval_auc(sub):
        ys, ss = [], []
        for s in range(0, len(sub), 8):   # 2026-12-16：验证批 32→8，CPU 内存不够（105MB 分配失败）
            b = [rows[i] for i in sub[s:s + 8]]
            fa = embed([ok[r["a"]] for r in b]); fb = embed([ok[r["b"]] for r in b])
            ss += (fa * fb).sum(dim=1).cpu().numpy().tolist()
            ys += [r["y"] for r in b]
        y, s = np.array(ys), np.array(ss)
        order = np.argsort(s); ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
        pos, neg = y.sum(), len(y) - y.sum()
        return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))

    a0 = eval_auc(te)
    print(f"训前 AUC = {a0:.4f}", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad] + [temp], lr=args.lr)
    best_auc, best_path, bad = a0, None, 0

    for ep in range(args.epochs):
        model.train()
        # 正负平衡：同款对不够就重复到和不同款对等量，否则 batch 里正样本太少
        pos_tr = [i for i in tr if rows[i]["y"] > 0.5]
        neg_tr = [i for i in tr if rows[i]["y"] <= 0.5]
        if pos_tr and len(pos_tr) < len(neg_tr):
            reps = int(np.ceil(len(neg_tr) / len(pos_tr)))
            bal = (pos_tr * reps)[:len(neg_tr)] + neg_tr
        else:
            bal = list(tr)
        random.shuffle(bal)
        tot, n = 0.0, 0
        for s0 in range(0, len(bal) - args.batch + 1, args.batch):
            batch = [rows[i] for i in bal[s0:s0 + args.batch]]
            fa = embed([ok[r["a"]] for r in batch])
            fb = embed([ok[r["b"]] for r in batch])
            B = len(batch)
            logits = (fa @ fb.T) / temp
            lab = torch.arange(B, device=device)
            posmask = torch.tensor([r["y"] > 0.5 for r in batch], dtype=torch.bool, device=device)
            if int(posmask.sum()) == 0:
                continue
            same = torch.zeros(B, B, dtype=torch.bool, device=device)
            for i in range(B):
                for j in range(B):
                    if batch[i]["a"] == batch[j]["a"] or batch[i]["b"] == batch[j]["b"]:
                        same[i, j] = True
            same.fill_diagonal_(False)
            lm = logits.masked_fill(same, -1e9); lt = logits.T.masked_fill(same.T, -1e9)
            # 只在「同款对」的锚点上算 InfoNCE；不同款对的 b 当作 in-batch 负样本
            loss = 0.5 * (nn.functional.cross_entropy(lm[posmask], lab[posmask])
                          + nn.functional.cross_entropy(lt[posmask], lab[posmask]))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.detach()); n += 1
        model.eval()
        # 先存后验：别让验证阶段 OOM 把整轮训练白跑（2026-12-16 踩过两次）
        torch.save({"state": model.state_dict(), "epoch": ep + 1, "k": args.k},
                   BASE / "finetuned_epoch_last.pt")
        a1 = eval_auc(te)
        print(f"epoch {ep+1}: loss {tot/max(1,n):.4f} | val AUC {a1:.4f}", flush=True)
        if a1 > best_auc:
            best_auc = a1; bad = 0
            best_path = BASE / (args.out or "finetuned_gpu_best.pt")
            torch.save({"state": model.state_dict(), "auc": a1, "k": args.k}, best_path)
            print(f"  NEW BEST -> {best_path.name}", flush=True)
        else:
            bad += 1
            if bad >= args.patience:
                print("早停"); break

    print(f"训前 {a0:.4f} -> 最佳 {best_auc:.4f} -> {best_path}")


if __name__ == "__main__":
    main()
