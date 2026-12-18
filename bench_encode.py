# -*- coding: utf-8 -*-
"""
Chinese-CLIP CPU 编码基准
=========================
用本地已有图片（calibration/）测纯编码耗时，把网络变量排除掉。
输出：模型加载耗时、单张/批量耗时、峰值内存、维度、L2 归一化校验。

用法：
    python bench_encode.py            # 默认 24 张，batch=8
    python bench_encode.py --n 48 --batch 16
"""
from __future__ import annotations

import argparse
import os
import time
import tracemalloc
from pathlib import Path

import numpy as np
from PIL import Image

# 国内直连 huggingface.co 不通，走镜像；可用 HF_ENDPOINT 覆盖
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

BASE = Path(__file__).resolve().parent
MODEL = "OFA-Sys/chinese-clip-vit-base-patch16"


def collect_images(n: int) -> list[Path]:
    dirs = [BASE / "calibration", BASE / "calibration" / "market_positive3"]
    files: list[Path] = []
    for d in dirs:
        if d.exists():
            files += sorted(d.glob("*.jpg"))
    if len(files) < n:
        raise SystemExit(f"本地图不够：只有 {len(files)} 张")
    # 均匀取样，避免全取同一组
    step = max(1, len(files) // n)
    return files[::step][:n]


def rss_mb() -> float:
    try:
        import psutil  # 可选
        return psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024
    except Exception:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(),
                                                 ctypes.byref(pmc), pmc.cb)
        return pmc.WorkingSetSize / 1024 / 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    print(f"[1/4] 加载模型 {MODEL}（首次会下载约 600MB）")
    import torch
    from transformers import ChineseCLIPModel, ChineseCLIPProcessor

    torch.set_num_threads(max(1, (os.cpu_count() or 4)))
    t0 = time.time()
    model = ChineseCLIPModel.from_pretrained(MODEL).eval()
    proc = ChineseCLIPProcessor.from_pretrained(MODEL)
    load_s = time.time() - t0
    print(f"      加载完成 {load_s:.1f}s  线程数 {torch.get_num_threads()}  内存 {rss_mb():.0f}MB")

    files = collect_images(args.n)
    print(f"[2/4] 准备 {len(files)} 张本地图")

    # 计时：预处理 + 编码分开算
    imgs, t_pre = [], 0.0
    for f in files:
        t = time.time()
        im = Image.open(f).convert("RGB")
        if max(im.size) > 1200:
            im.thumbnail((1200, 1200), Image.LANCZOS)
        imgs.append(im)
        t_pre += time.time() - t

    print(f"[3/4] 编码（batch={args.batch}）")
    vecs = []
    t_enc = time.time()
    with torch.no_grad():
        for i in range(0, len(imgs), args.batch):
            chunk = imgs[i:i + args.batch]
            inputs = proc(images=chunk, return_tensors="pt")
            # transformers 4.x/5.x 的 get_image_features 返回类型不一致，
            # 直接用 vision 塔 + 投影层，行为稳定且与官方 image_features 等价
            vision = model.vision_model(pixel_values=inputs["pixel_values"])
            feat = model.visual_projection(vision.pooler_output)
            feat = feat / feat.norm(p=2, dim=-1, keepdim=True)
            vecs.append(feat.cpu().numpy().astype("float32"))
            el = time.time() - t_enc
            done = min(i + args.batch, len(imgs))
            print(f"      {done}/{len(imgs)}  {el:.1f}s  均 {el/done:.2f}s/张  内存 {rss_mb():.0f}MB")
    t_enc = time.time() - t_enc

    mat = np.vstack(vecs)
    print(f"[4/4] 结果")
    print(f"      向量 {mat.shape}  维度 {mat.shape[1]}")
    print(f"      L2 范数 min={np.linalg.norm(mat,axis=1).min():.6f} max={np.linalg.norm(mat,axis=1).max():.6f}（应≈1.0）")
    print(f"      相似度范围 {float((mat@mat.T).min()):.4f} ~ {float((mat@mat.T).max()):.4f}")
    print(f"      预处理合计 {t_pre:.2f}s（{t_pre/len(imgs)*1000:.0f}ms/张）")
    print(f"      编码合计 {t_enc:.2f}s（{t_enc/len(imgs):.2f}s/张，batch={args.batch}）")
    print(f"      峰值内存 {rss_mb():.0f}MB")

    # 全量推算
    per = t_enc / len(imgs)
    for total, label in ((14883, "文胸全量 14,883 张"), (10060, "仅 ODS 10,060 张")):
        h = total * per / 3600
        print(f"      推算 {label}：{h:.1f} 小时（纯编码，不含下载）")


if __name__ == "__main__":
    main()
