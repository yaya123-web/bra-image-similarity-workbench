# -*- coding: utf-8 -*-
"""C-RADIOv4 索引：与 DINOv2 索引 key 对齐，供双模型并行打分。

为什么独立目录
--------------
DINOv2 索引(image_index/)保留不动，随时可回滚。本脚本输出到 image_index_cradio/。
两个索引的 keys.json 完全同序（直接复用 DINOv2 的 keys），server 可以用同一个
位置索引 n 同时取两路向量，不需要重新对齐。

向量口径（2026-12-10 校准确定的最优方案）
------------------------------------------
C-RADIOv4 summary (2304) = [SigLIP2-g 语义CLS 1152 | DINOv3-7B 视觉CLS 1152]
对撞 70+21 条金标准：融合 视觉75%+语义25% 综合 AUC 0.894，优于 DINOv2 的 0.849。
但这里输出**拼接的 2304 维**（各自 L2 后按权重缩放再拼接），而不是加权成一维——
这样 server 端可以灵活调权重，不必重建索引。

    v = concat( 0.25 * norm(sig), 0.75 * norm(dino) )   # 未经最终归一化
    query·doc 时两路点积相加即等价于融合分

用法
----
    python build_index_cradio.py --limit 100       # 小批量测速（写到 image_index_cradio/staging）
    python build_index_cradio.py --activate        # 全量，正式输出
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")   # 模型已本地化，禁止联网

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
import build_index as bi  # noqa: E402
from transformers import AutoModel, CLIPImageProcessor  # noqa: E402

BASE = Path(__file__).resolve().parent
SRC_INDEX = BASE / "image_index"          # DINOv2 索引（复用 keys）
OUT_ROOT = BASE / "image_index_cradio"
MODEL_DIR = BASE / "models" / "C-RADIOv4-SO400M"
DIM = 2304
SEM_DIM = 1152
VIS_DIM = 1152
ALPHA_SEM = 0.25   # 语义权重
BETA_VIS = 0.75    # 视觉权重


class CRadioEncoder:
    def __init__(self):
        self.model = AutoModel.from_pretrained(str(MODEL_DIR), trust_remote_code=True).eval()
        self.proc = CLIPImageProcessor.from_pretrained(str(MODEL_DIR))

    def encode(self, images):
        """返回 (B,2304) 融合向量：前1152语义(×0.25)，后1152视觉(×0.75)，各自L2。"""
        with torch.no_grad():
            x = self.proc(images=images, return_tensors="pt", do_resize=True)["pixel_values"]
            summary = self.model(x)[0]            # (B,2304)
        sig = F.normalize(summary[:, :SEM_DIM], p=2, dim=-1) * ALPHA_SEM
        vis = F.normalize(summary[:, SEM_DIM:], p=2, dim=-1) * BETA_VIS
        out = torch.cat([sig, vis], dim=-1)       # (B,2304)
        return out.numpy().astype("float32")


def main():
    ap = argparse.ArgumentParser(description="C-RADIOv4 索引（与 DINOv2 key 对齐）")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--shard", type=int, default=800)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--activate", action="store_true")
    args = ap.parse_args()

    out_dir = OUT_ROOT if args.activate else OUT_ROOT / "staging"
    shard_dir = out_dir / "shards_cadio"
    shard_dir.mkdir(parents=True, exist_ok=True)

    # 直接复用 DINOv2 索引的 keys —— 保证两索引位置完全对齐
    src_keys = json_load(SRC_INDEX / "keys.json")
    if args.limit:
        src_keys = src_keys[:args.limit]
    print(f"[1/4] 复用 DINOv2 keys {len(src_keys)} 条，保证位置对齐")

    done_keys = set()
    shard_files = sorted(shard_dir.glob("shard_*.npz"))
    for f in shard_files:
        try:
            d = np.load(f, allow_pickle=True)
            done_keys.update(str(k) for k in d["keys"].tolist())
        except Exception:
            print(f"      [warn] 分块损坏 {f.name}")
    pending = [k for k in src_keys if bi.key_of(k) not in done_keys]
    print(f"      已编码 {len(done_keys)}，还需 {len(pending)}")

    print(f"[2/4] 下载 + 闸门 + C-RADIOv4 编码")
    enc = CRadioEncoder()
    stats = {"ok": len(done_keys), "dup": 0, "invalid": 0, "download_failed": 0}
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
        futs = {ex.submit(bi.fetch_and_gate, k): k for k in pending}
        batch_imgs, batch_meta = [], []
        processed = 0
        for fut in as_completed(futs):
            k = futs[fut]
            data, dig, size, why = fut.result()
            processed += 1
            if data is None:
                stats["download_failed" if why.startswith("download") else "invalid"] += 1
                continue
            try:
                im = bi.prepare_image(data).resize((224, 224), Image.LANCZOS)
            except Exception:
                stats["invalid"] += 1
                continue
            batch_imgs.append(im)
            batch_meta.append(k)
            if len(batch_imgs) >= args.batch:
                buf_v.append(enc.encode(batch_imgs))
                buf_k.extend([bi.key_of(m) for m in batch_meta])
                stats["ok"] += len(batch_meta)
                batch_imgs, batch_meta = [], []
                if len(buf_k) >= args.shard:
                    flush()
            if processed % 300 == 0:
                el = time.time() - t0
                print(f"      {processed}/{len(pending)} 成功 {stats['ok']} 失败 "
                      f"{stats['download_failed']+stats['invalid']} {el:.0f}s "
                      f"均 {el/processed:.2f}s/条", flush=True)
        if batch_imgs:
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

    # 输出 keys 直接拷贝 DINOv2 的（保持严格同序），截断到实际向量行数
    keys_out = src_keys[:len(mat)]
    np.save(out_dir / "vectors.npy", mat)
    (out_dir / "keys.json").write_text(json_dumps(keys_out), encoding="utf-8")
    meta = {
        "version": f"cradio-v4-{date.today():%Y%m%d}",
        "count": int(mat.shape[0]), "dim": DIM,
        "zone_dim": DIM, "zone_count": 1, "zones": ["summary融合"],
        "model": "nvidia/C-RADIOv4-SO400M",
        "fusion": {"sem_dim": SEM_DIM, "vis_dim": VIS_DIM,
                   "alpha_sem": ALPHA_SEM, "beta_vis": BETA_VIS,
                   "note": "前1152语义×0.25 + 后1152视觉×0.75，各自L2；点积即融合分"},
        "built_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1), "stats": stats,
        "index_type": "flat-ip-cradio-v4-fusion",
        "aligned_with": "image_index/keys.json (同序)",
    }
    (out_dir / "meta.json").write_text(json_dumps(meta, pretty=True), encoding="utf-8")
    print(f"[4/4] 写入 {out_dir} 向量 {mat.shape} 用时 {meta['elapsed_sec']}s")


def json_load(p):
    import json
    return json.loads(Path(p).read_text(encoding="utf-8"))


def json_dumps(o, pretty=False):
    import json
    return json.dumps(o, ensure_ascii=False, indent=2 if pretty else None)


if __name__ == "__main__":
    main()
