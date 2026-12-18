# -*- coding: utf-8 -*-
"""DINOv2 建库（替代 Chinese-CLIP 四区编码）

为什么换
--------
运营 2026-12-08 要求试 DINOv2。在 21 对金标准（他亲手判的 12 同款 / 9 不同款）上对撞：

    方案                  同款min  不同款max  AUC
    CLIP 四区（原线上）     0.8637   0.9143    0.7870
    DINOv2 整图            0.7987   0.9148    0.9259  ← 采用
    DINOv2 四区均值        0.7508   0.8932    0.8148
    DINOv2 四区取最小      0.2972   0.8415    0.6852
    DINOv2-large 整图      0.7708   0.9204    0.9167  ← 反而略差，且慢 3 倍

AUC 0.787 → 0.926（+0.139）。而且整图只要 1 次前向（CLIP 四区要 4 次），
768 维比 2048 维小 2.7 倍 —— 又快又省。

为什么整图比四区好
------------------
DINOv2 是自监督训练，CLS token 会自然聚焦主体，不需要人工切四区。
而 CLIP 是图文对齐训练，整图会被人脸/背景/文案干扰，所以之前要靠裁四区来救。

不改原 build_index.py
--------------------
保留它做回滚（CLIP 四区那套），本脚本独立输出到 image_index/。
texture / color / photo_type 三个辅助索引与编码器无关，继续复用。

用法
----
    python build_index_dino.py --activate            # 全量重建
    python build_index_dino.py --limit 100           # 小批量试跑
"""
from __future__ import annotations

import argparse
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime
from pathlib import Path

import numpy as np
from PIL import Image

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import sys
sys.path.insert(0, ".")
import build_index as bi  # noqa: E402  复用采集 / 下载 / 闸门 / 预处理

BASE = Path(__file__).resolve().parent
INDEX_ROOT = BASE / "image_index"
MODEL_NAME = "facebook/dinov2-base"
DIM = 768
INPUT = 256


class DinoEncoder:
    def __init__(self, device: str = "cpu"):
        from transformers import AutoImageProcessor, Dinov2Model
        self.torch = __import__("torch")
        self.device = device
        self.model = Dinov2Model.from_pretrained(MODEL_NAME).to(device).eval()
        self.proc = AutoImageProcessor.from_pretrained(MODEL_NAME)

    def encode(self, images):
        """全部 patch token 平均，不用 CLS。

        21 对金标准（12 同款 / 9 不同款）实测：
            CLS         同款min 0.7987 / 不同款max 0.9148 / AUC 0.9167
            中心 8×8    同款min 0.8880 / 不同款max 0.9269 / AUC 0.9524
            中心 10×10  同款min 0.8771 / 不同款max 0.9288 / AUC 0.9524
            **全部 16×16 同款min 0.8572 / 不同款max 0.8686 / AUC 0.9762**

        patch 平均比 CLS 好，也反直觉地比"只取中心"好：
        CLS 是单一全局向量，会被最显著的区域（人脸、大字）主导；
        patch 平均等于把 256 个局部特征摊平，任何一块都压不过其他块，
        营销海报上的代言人脸和文字因此被稀释掉了。

        运营 2026-12-08 反馈的「赵今麦代言海报搜不到」就是 CLS 被脸主导的典型。
        """
        torch = self.torch
        with torch.no_grad():
            inp = self.proc(images=images, return_tensors="pt").to(self.device)
            out = self.model(**inp)
            f = out.last_hidden_state[:, 1:, :].mean(dim=1)   # 256 个 patch 平均
            f = f / f.norm(p=2, dim=-1, keepdim=True)
        return f.cpu().numpy().astype("float32")


def main():
    ap = argparse.ArgumentParser(description="DINOv2 建库")
    ap.add_argument("--source", default="jst,comp,rank,search,ods")
    ap.add_argument("--workers", type=int, default=12)
    # batch 不能用 32：patch 平均的输出是 (B,256,768)，中间激活比 CLS 大一个数量级，
    # 32 条一次性前向会 OOM（实测 11,100 条时崩，尝试分配 101MB 失败）。16 条稳。
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--shard", type=int, default=800)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--activate", action="store_true")
    args = ap.parse_args()
    args.source = [s.strip() for s in args.source.split(",") if s.strip()]

    out_dir = INDEX_ROOT
    shard_dir = out_dir / "shards_dino"
    shard_dir.mkdir(parents=True, exist_ok=True)
    version = f"dinov2-pm-{date.today():%Y%m%d}"

    print(f"[1/4] 收集图片清单（来源={','.join(args.source)}）")
    items = bi.collect_sources(args.source, 0)
    if args.limit:
        items = items[: args.limit]
    print(f"      共 {len(items)} 条候选")

    done_keys, shard_files = set(), sorted(shard_dir.glob("shard_*.npz"))
    for f in shard_files:
        try:
            d = np.load(f, allow_pickle=True)
            done_keys.update(str(k) for k in d["keys"].tolist())
        except Exception:
            print(f"      [warn] 分块损坏 {f.name}")
    pending = [it for it in items if bi.key_of(it) not in done_keys]
    print(f"      已编码 {len(done_keys)}，还需 {len(pending)}")

    print(f"[2/4] 下载 + 闸门 + DINOv2 编码（{MODEL_NAME}）")
    enc = DinoEncoder(args.device)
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
                      f"{el:.0f}s  均 {el/processed:.2f}s/条")
        if batch_meta:
            buf_v.append(enc.encode(batch_imgs))
            buf_k.extend([bi.key_of(m) for m in batch_meta])
            stats["ok"] += len(batch_meta)
    flush()

    print(f"[3/4] 合并 {shard_seq} 个分块")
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

    np.save(out_dir / "vectors.npy", mat)
    (out_dir / "keys.json").write_text(json.dumps(keys_out, ensure_ascii=False), encoding="utf-8")
    meta = {
        "version": version, "count": int(mat.shape[0]), "dim": int(mat.shape[1]),
        # 单区：整图编码，没有分区概念。zone_count=1 时 server.zone_scores 走点积快路径。
        "zone_dim": DIM, "zone_count": 1, "zones": ["整图"],
        "model": MODEL_NAME, "input": INPUT,
        "built_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1), "stats": stats,
        "index_type": "flat-ip-dino-patchmean", "pooling": "mean-patch-256", "sources": args.source,
        "note": "DINOv2 自监督，整图 CLS token。21 对金标准 AUC 0.9259（CLIP 四区 0.7870）",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    print(f"[4/4] 已写入 {out_dir}  向量 {mat.shape}  用时 {meta['elapsed_sec']}s")
    print(f"      成功 {stats['ok']} 重复 {stats['dup']} 无效 {stats['invalid']} "
          f"下载失败 {stats['download_failed']}")


if __name__ == "__main__":
    main()
