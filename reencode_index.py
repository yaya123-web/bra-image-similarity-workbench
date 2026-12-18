# -*- coding: utf-8 -*-
"""用微调后的模型重编码整库索引。

为什么需要
----------
微调改的是「图片→向量」这个编码器本身。新旧模型的向量不在同一个空间里，
拿旧索引去和新模型算的分数没有意义——所以微调完必须用新模型把索引里
所有图片重新过一遍，产出新索引目录，再把 active_index.txt 指过去。

用法
----
    python reencode_index.py --ckpt finetuned_gpu_best.pt --out image_index_dinov3_ft
    python reencode_index.py --limit 50          # 小批量试跑
    # 跑完：echo image_index_dinov3_ft > active_index.txt 然后重启服务

输出
----
    out/keys.json      （从源索引复制，顺序不变）
    out/vectors.npy    （n × 1024 float32）
    out/meta.json      （version = dinov3-ft-<日期>，note 写明来源 ckpt）
    out/texture.npy    （复制：纹理是 LBP 直方图，与模型无关）
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, FIRST_COMPLETED, wait
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parent
SRC = BASE / "image_index_dinov3"
MODEL_PRE = r"C:/Users/HZ/.cache/modelscope/models/facebook--dinov3-vitl16-pretrain-lvd1689m/snapshots/master"
N_REGISTER = 4


def fetch(url: str, timeout: int = 20):
    import urllib.request
    from urllib.parse import quote
    u = url.strip()
    if u.startswith("//"):
        u = "https:" + u
    req = urllib.request.Request(quote(u, safe=":/?&=%#+@!$'()*,;~"),
                                 headers={"User-Agent": "Mozilla/5.0",
                                          "Referer": "https://www.taobao.com/"})
    for _ in range(2):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception:
            time.sleep(0.3)
    return None


def load_img(url: str):
    for _ in range(2):
        try:
            data = fetch(url)
            if not data:
                continue
            return Image.open(io.BytesIO(data)).convert("RGB")
        except Exception:
            pass
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--out", default=str(BASE / "image_index_dinov3_ft"))
    ap.add_argument("--ckpt", required=True, help="微调权重（finetuned_*_best.pt）")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    import torch
    torch.set_num_threads(8)
    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (
        "cuda" if args.device == "cuda" else "cpu")

    src, out = Path(args.src), Path(args.out)
    keys = json.loads((src / "keys.json").read_text(encoding="utf-8"))
    n = len(keys)
    if args.limit:
        n = min(n, args.limit)
    print(f"源索引 {len(keys)} 条，本次重编码 {n} 条 | device={device}", flush=True)

    # 模型 + 微调权重
    from transformers import AutoModel
    _mp = MODEL_PRE
    if not Path(_mp).exists():
        try:
            from modelscope import snapshot_download
            _mp = snapshot_download("facebook/dinov3-vitl16-pretrain-lvd1689m")
        except Exception:
            _mp = "facebook/dinov3-vitl16-pretrain-lvd1689m"
    print("model path:", _mp, flush=True)
    model = AutoModel.from_pretrained(_mp).to(device).eval()
    ck = torch.load(args.ckpt, map_location="cpu")
    state = ck.get("state", ck) if isinstance(ck, dict) else ck
    missing = model.load_state_dict(state, strict=False)
    print(f"权重已载入（missing={len(missing[0])} unexpected={len(missing[1])}）", flush=True)
    # 2026-12-17：载完权重立刻释放 checkpoint 副本（1.2G，CPU 内存紧时直接 OOM）
    del ck, state
    import gc; gc.collect()
    for p in model.parameters():
        p.requires_grad = False

    img_size = 224
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)

    out.mkdir(parents=True, exist_ok=True)
    vecs = np.zeros((len(keys), 1024), dtype="float32")
    done = np.zeros(len(keys), dtype=bool)

    # 断点续传：已有中间文件就接着来
    part_v, part_d = out / "_part_vectors.npy", out / "_part_done.npy"
    if part_v.exists() and part_d.exists():
        try:
            pv = np.load(part_v)
            pd = np.load(part_d)
            if pv.shape == vecs.shape:
                vecs, done = pv, pd
                print(f"续跑：已完成 {int(done.sum())}/{len(keys)}", flush=True)
        except Exception:
            pass

    t0 = time.time()
    ok = fail = 0
    buf_imgs, buf_ix = [], []

    def flush():
        nonlocal buf_imgs, buf_ix, ok
        if not buf_imgs:
            return
        x = torch.stack([torch.from_numpy(np.asarray(im.resize((img_size, img_size)), dtype=np.uint8))
                         .permute(2, 0, 1).float() / 255.0 for im in buf_imgs]).to(device)
        x = (x - mean) / std
        with torch.no_grad():
            h = model(pixel_values=x).last_hidden_state
            feats = h[:, 0, :] + h[:, 1 + N_REGISTER:, :].mean(dim=1)
            feats = feats / feats.norm(p=2, dim=-1, keepdim=True)
        arr = feats.cpu().numpy().astype("float32")
        for k, ix in enumerate(buf_ix):
            vecs[ix] = arr[k]
        done[buf_ix] = True
        ok += len(buf_ix)
        buf_imgs, buf_ix = [], []

    todo = [i for i in range(len(keys)) if not done[i] and keys[i].get("img_url")]
    # 2026-12-17：ex.map 会把 2 万多张图 Futures 结果全堆在内存里（几十 GB 级别）导致 OOM。
    # 改成滑动窗口：同时在途的下载最多 workers*2 张，编完一张再提交下一张。
    cnt = 0
    window = max(args.workers * 2, 4)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        it = iter(todo)
        pending = {}
        for _ in range(min(window, len(todo))):
            i = next(it, None)
            if i is None:
                break
            pending[ex.submit(load_img, keys[i]["img_url"])] = i
        while pending:
            done_set, _ = wait(list(pending.keys()), return_when=FIRST_COMPLETED)
            for fut in done_set:
                i = pending.pop(fut)
                cnt += 1
                im = fut.result()
                if im is None:
                    fail += 1
                else:
                    buf_imgs.append(im)
                    buf_ix.append(i)
                    if len(buf_imgs) >= args.batch:
                        flush()
                if cnt % 500 == 0:
                    print(f"  {cnt}/{len(todo)} ok={ok} fail={fail} {(time.time()-t0)/cnt:.2f}s/张", flush=True)
                    np.save(part_v, vecs); np.save(part_d, done)
                ni = next(it, None)
                if ni is not None:
                    pending[ex.submit(load_img, keys[ni]["img_url"])] = ni
    flush()
    np.save(part_v, vecs); np.save(part_d, done)

    np.save(out / "vectors.npy", vecs)
    (out / "keys.json").write_text(json.dumps(keys, ensure_ascii=False), encoding="utf-8")
    meta = {
        "version": f"dinov3-ft-{datetime.now():%Y%m%d}",
        "count": len(keys), "dim": 1024, "zone_dim": 1024, "zone_count": 1,
        "zones": "whole", "model": f"dinov3-vitl16 + {Path(args.ckpt).name}",
        "input": img_size, "built_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "index_type": "dinov3", "pooling": "cls+patch_mean", "source_ckpt": str(args.ckpt),
        "note": "微调模型重编码；texture.npy 与模型无关已复制；jst_multi 仍为旧模型向量",
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    # 纹理表与模型无关，直接复制（顺序与 keys 一致）
    if (src / "texture.npy").exists():
        import shutil
        shutil.copyfile(src / "texture.npy", out / "texture.npy")
        for nm in ("texture.meta.json", "texture_meta.json"):
            if (src / nm).exists():
                shutil.copyfile(src / nm, out / nm)

    for f in (part_v, part_d):
        try: f.unlink()
        except Exception: pass

    print(f"完成：{out}  ok={ok} fail={fail} 耗时 {(time.time()-t0)/60:.1f} 分钟")
    print("切索引: echo ", out.name, " > active_index.txt  然后重启服务")


if __name__ == "__main__":
    main()
