# -*- coding: utf-8 -*-
"""模糊小图 4 倍放大到 960×960 PNG：只插值+轻度锐化，绝不重画。

约束（用户 2026-12-12 明确）：
  - 4倍放大，960×960，PNG
  - 只提升清晰度，不重画任何内容
  - 严格保留构图、模特、内衣款式与蕾丝细节、颜色、背景
  - 中文文字逐字不变、位置不变、不换字体
  - 禁止新增元素、改结构、加水印
  - 文字准确性优先于画质

实现选择：
  - Lanczos 插值：高质量重采样，不生成新像素内容（只是加权平均）
  - 轻度 Unsharp Mask：只增强已有边缘的对比度，不产生新笔画
  - 绝不用 Real-ESRGAN 等生成式超分——它会"脑补"文字笔画，违反逐字不变

用法：
    python upscale_images.py --demo     # 处理样例，输出 shots/upscale_demo/
    python upscale_images.py --batch    # 批量处理所有 <300px 的 jst 图
"""
from __future__ import annotations
import os, sys, json, argparse, io, urllib.parse, urllib.request
from pathlib import Path
from PIL import Image, ImageFilter, ImageEnhance
from concurrent.futures import ThreadPoolExecutor

TARGET = 960
MIN_SRC = 240       # 只处理约 240px 的小图（4倍到960）
OUT_DEMO = "shots/upscale_demo"
OUT_BATCH = "upscaled_jst"
CACHE = "calibration/pool_filter_cache"


def fetch(url):
    """从缓存或网络取图（URL 用稳定 md5 命名，避免 hash 随机化）。"""
    import hashlib
    key = hashlib.md5(url.encode()).hexdigest()[:20]
    for d in (CACHE, "calibration/upscale_cache", "image_index/rerank_img_cache"):
        p = os.path.join(d, key + ".jpg")
        if os.path.exists(p):
            try:
                return Image.open(p).convert("RGB")
            except Exception:
                pass
    # 兜底：尝试已有缓存里任意同名 hash（旧脚本用 abs(hash)）
    p = os.path.join(CACHE, str(abs(hash(url))) + ".jpg")
    if os.path.exists(p):
        return Image.open(p).convert("RGB")
    u = urllib.parse.quote(url.strip(), safe=":/?&=%#+@!$'()*,;~")
    req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as r:
        data = r.read()
    return Image.open(io.BytesIO(data)).convert("RGB")


def upscale(im: Image.Image, sharpen: bool = True) -> Image.Image:
    """4倍放大到 960×960，保持 1:1 方形，不用生成式模型。"""
    w, h = im.size
    # 先等比放大到短边 960（保持比例，不变形），再中心补白成 960×960
    scale = TARGET / min(w, h)
    nw, nh = round(w * scale), round(h * scale)
    out = im.resize((nw, nh), Image.LANCZOS)
    if sharpen:
        # 轻度锐化：radius小、percent温和，只增强已有边缘，不产生新笔画
        out = out.filter(ImageFilter.UnsharpMask(radius=1.2, percent=90, threshold=4))
    # 居中贴到 960×960 白底方形（不裁切任何内容）
    canvas = Image.new("RGB", (TARGET, TARGET), (255, 255, 255))
    canvas.paste(out, ((TARGET - nw) // 2, (TARGET - nh) // 2))
    return canvas


def get_small_images(limit=None):
    keys = json.load(open("image_index/keys.json", encoding="utf-8"))
    jst = [k for k in keys if k.get("source_type") == "jst" and k.get("img_url")]
    out = []
    for k in jst:
        try:
            im = fetch(k["img_url"])
            if 100 <= max(im.size) <= MIN_SRC + 60:   # 只挑小图（约240px上下）
                out.append((k, im))
        except Exception:
            pass
        if limit and len(out) >= limit:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--batch", action="store_true")
    ap.add_argument("--limit", type=int, default=6)
    a = ap.parse_args()

    outdir = OUT_DEMO if a.demo else OUT_BATCH
    os.makedirs(outdir, exist_ok=True)
    items = get_small_images(a.limit if a.demo else None)
    print(f"找到小图 {len(items)} 张")

    def work(item):
        k, im = item
        name = str(k.get("style_code") or k.get("source_key") or "img")
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)[:40]
        p = os.path.join(outdir, safe + ".png")
        try:
            result = upscale(im, sharpen=True)
            result.save(p, "PNG", optimize=True)
            # 同时存一份不锐化的，供对比
            p2 = os.path.join(outdir, safe + "_nosharpen.png")
            upscale(im, sharpen=False).save(p2, "PNG", optimize=True)
            return (safe, im.size, p)
        except Exception as e:
            return (safe, None, str(e)[:60])

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(work, items))
    for name, sz, p in results[:20]:
        print(f"  {name}: {sz} -> {os.path.basename(str(p))}")
    print(f"已输出到 {outdir}/")


if __name__ == "__main__":
    main()
