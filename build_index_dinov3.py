# -*- coding: utf-8 -*-
"""DINOv3 ViT-L/16 建库（方案B，2026-12-12）

为什么换
--------
同批80条金标准公平对撞（CLS+patch均值）：
    DINOv2-base patch均值   AUC 0.8074  ← 当前线上
    DINOv3-L CLS+patch      AUC 0.8528  ← +4.5点
DINOv3 有4个register token，patch均值要跳过前5个token（1 CLS + 4 register）。

代价
----
CPU 8线程 0.45s/张 → 全库19119张约144分钟。8线程最优（12线程反而变慢）。
不覆盖现有 image_index/，独立输出到 image_index_dinov3/，可随时回退。

用法
----
    python build_index_dinov3.py              # 全量建库（约2.4小时，可断点续传）
    python build_index_dinov3.py --limit 100  # 小批量试跑
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import sys
sys.path.insert(0, ".")
import build_index as bi  # noqa: E402  复用采集 / 下载 / 闸门 / 预处理

BASE = Path(__file__).resolve().parent
INDEX_ROOT = BASE / "image_index_dinov3"
MODEL_NAME = "C:/Users/HZ/.cache/modelscope/models/facebook--dinov3-vitl16-pretrain-lvd1689m/snapshots/master"
DIM = 1024
INPUT = 224          # DINOv3 原生 224（patch16 → 14x14=196 patch + 1 CLS + 4 register）
N_REGISTER = 4


class DinoV3Encoder:
    def __init__(self, device: str = "cpu", threads: int = 8):
        import torch
        from transformers import AutoImageProcessor, AutoModel
        torch.set_num_threads(threads)
        self.torch = torch
        self.device = device
        self.model = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()
        self.proc = AutoImageProcessor.from_pretrained(MODEL_NAME)

    def encode(self, images):
        """CLS + patch均值（跳过4个register token）—— 金标准AUC 0.8528 的最佳配置。"""
        torch = self.torch
        with torch.no_grad():
            inp = self.proc(images=images, return_tensors="pt")
            x = inp["pixel_values"].to(self.device)
            out = self.model(pixel_values=x)
            h = out.last_hidden_state            # (B, 1+4+196, 1024)
            feat = h[:, 0, :] + h[:, 1 + N_REGISTER:, :].mean(dim=1)
            feat = feat / feat.norm(p=2, dim=-1, keepdim=True)
        return feat.cpu().numpy().astype("float32")


def main():
    ap = argparse.ArgumentParser(description="DINOv3 建库")
    ap.add_argument("--source", default="jst,comp,rank,search,ods")
    ap.add_argument("--workers", type=int, default=12, help="下载并发（与推理线程数独立）")
    ap.add_argument("--threads", type=int, default=8, help="torch推理线程，8最优")
    ap.add_argument("--batch", type=int, default=8, help="DINOv3比v2大，batch减半防OOM")
    ap.add_argument("--shard", type=int, default=800)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    args.source = [s.strip() for s in args.source.split(",") if s.strip()]

    INDEX_ROOT.mkdir(parents=True, exist_ok=True)
    shard_dir = INDEX_ROOT / "shards_dinov3"
    shard_dir.mkdir(parents=True, exist_ok=True)
    version = f"dinov3-l16-{datetime.now():%Y%m%d}"

    print(f"[1/4] 收集图片清单（来源={','.join(args.source)}）", flush=True)
    items = bi.collect_sources(args.source, 0)
    if args.limit:
        items = items[: args.limit]
    print(f"      共 {len(items)} 条候选", flush=True)

    done_keys, shard_files = set(), sorted(shard_dir.glob("shard_*.npz"))
    for f in shard_files:
        try:
            d = np.load(f, allow_pickle=True)
            done_keys.update(str(k) for k in d["keys"].tolist())
        except Exception:
            print(f"      [warn] 分块损坏 {f.name}", flush=True)
    pending = [it for it in items if bi.key_of(it) not in done_keys]
    print(f"      已编码 {len(done_keys)}，还需 {len(pending)}", flush=True)

    print(f"[2/4] 下载 + 闸门 + DINOv3 编码（threads={args.threads}, batch={args.batch}）", flush=True)
    enc = DinoV3Encoder(args.device, args.threads)
    stats = {"ok": len(done_keys), "dup": 0, "invalid": 0, "download_failed": 0}
    seen_hash = set()
    shard_seq = len(shard_files)
    buf_v, buf_k = [], []
    t0 = time.time()

    def flush():
        nonlocal buf_v, buf_k, shard_seq
        if not buf_v:
            return
        np.savez_compressed(shard_dir / f"shard_{shard_seq:04d}.npz",
                            vectors=np.vstack(buf_v).astype("float32"),
                            keys=np.array(buf_k, dtype=object))
        shard_seq += 1
        buf_v, buf_k = [], []

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(bi.fetch_and_gate, it): it for it in pending}
        batch_imgs, batch_meta = [], []
        processed = 0
        for fut in as_completed(futs):
            it = futs[fut]
            data, dig, size, why = fut.result()
            processed += 1
            if data is None:
                stats["download_failed" if why.startswith("download") else "invalid"] += 1
                continue
            if dig in seen_hash:
                stats["dup"] += 1
                continue
            seen_hash.add(dig)
            try:
                im = bi.prepare_image(data).resize((INPUT, INPUT), Image.LANCZOS)
            except Exception:
                stats["invalid"] += 1
                continue
            batch_imgs.append(im)
            batch_meta.append({**it, "image_hash": dig, "w": size[0], "h": size[1]})
            if len(batch_imgs) >= args.batch:
                buf_v.append(enc.encode(batch_imgs))
                buf_k.extend([bi.key_of(m) for m in batch_meta])
                stats["ok"] += len(batch_meta)
                batch_imgs, batch_meta = [], []
                if len(buf_k) >= args.shard:
                    flush()
            if processed % 300 == 0:
                el = time.time() - t0
                print(f"      {processed}/{len(pending)}  成功 {stats['ok']}  "
                      f"失败 {stats['download_failed']+stats['invalid']}  "
                      f"{el:.0f}s  均 {el/max(1,processed):.2f}s/条", flush=True)
        if batch_meta:
            buf_v.append(enc.encode(batch_imgs))
            buf_k.extend([bi.key_of(m) for m in batch_meta])
            stats["ok"] += len(batch_meta)
    flush()

    print(f"[3/4] 合并 {shard_seq} 个分块", flush=True)
    vs, ks = [], []
    for f in sorted(shard_dir.glob("shard_*.npz")):
        d = np.load(f, allow_pickle=True)
        vs.append(d["vectors"])
        ks.extend([str(k) for k in d["keys"].tolist()])
    if not vs:
        raise SystemExit("没有可用图片")
    mat = np.vstack(vs).astype("float32")

    meta_map = {bi.key_of(it): it for it in items}
    keys_out = []
    for k in ks:
        it = meta_map.get(k, {})
        keys_out.append({
            "source_type": it.get("source_type"), "source_key": it.get("source_key"),
            "img_url": it.get("img_url"), "shop_name": it.get("shop_name"),
            "style_code": it.get("style_code"), "item_id": it.get("item_id"),
            "item_name": it.get("item_name"), "category": it.get("category"),
        })

    np.save(INDEX_ROOT / "vectors.npy", mat)
    (INDEX_ROOT / "keys.json").write_text(json.dumps(keys_out, ensure_ascii=False), encoding="utf-8")
    meta = {
        "version": version, "count": int(mat.shape[0]), "dim": int(mat.shape[1]),
        "zone_dim": DIM, "zone_count": 1, "zones": ["整图"],
        "model": "facebook/dinov3-vitl16-pretrain-lvd1689m (via ModelScope)",
        "input": INPUT,
        "built_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1), "stats": stats,
        "index_type": "flat-ip-dinov3-cls-patchmean", "pooling": "cls+patch-mean-196",
        "sources": args.source,
        "note": "DINOv3 ViT-L/16；80条金标准 CLS+patch AUC 0.8528（DINOv2 0.8074）",
    }
    (INDEX_ROOT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[4/4] 已写入 {INDEX_ROOT}  向量 {mat.shape}  用时 {meta['elapsed_sec']}s", flush=True)
    print(f"      成功 {stats['ok']} 重复 {stats['dup']} 无效 {stats['invalid']} "
          f"下载失败 {stats['download_failed']}", flush=True)


if __name__ == "__main__":
    main()
