# -*- coding: utf-8 -*-
"""商品图预处理：OCR 去文字 + 主体裁剪（运营 2026-12-11 给定方法）。

为什么要做
----------
电商主图上大量文字（"学校推荐""2件10元""X型交叉带"）会被视觉模型当成强特征，
导致同款不同文案被判成不同款。而且整图送进模型时，文字被遮掉后剩下的空白区
仍占几百个 patch token，稀释商品特征。所以：先去文字，再裁主体。

关键原则（照运营要求）
----------------------
1. 不用模糊/黑块遮挡 —— 遮挡痕迹本身会变成更强的特征。
   OCR 检测到文字框后，用「图片边框区域的中位色」填充，让文字区变回背景色。
2. 遮完文字必须裁剪主体 —— 否则等于没遮。用边缘密度找主体外接框，
   裁不准时用 --crop center 中心裁 72%。

用法
----
    from image_preprocess import clean_product_image
    im2 = clean_product_image(pil_image)          # 默认 OCR去字 + 边缘裁剪
    im2 = clean_product_image(pil, mode="center") # 中心裁 72%
"""
from __future__ import annotations

import numpy as np
from PIL import Image

_ocr = None


def get_ocr():
    global _ocr
    if _ocr is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr = RapidOCR()
    return _ocr


def median_border_color(arr: np.ndarray, band: int = 12) -> tuple[int, int, int]:
    """取图片四边 band 像素的中位色，作为填充色（文字区变回背景色）。"""
    h, w = arr.shape[:2]
    b = max(2, min(band, h // 10, w // 10))
    pixels = np.concatenate([
        arr[:b, :, :].reshape(-1, 3), arr[-b:, :, :].reshape(-1, 3),
        arr[:, :b, :].reshape(-1, 3), arr[:, -b:, :].reshape(-1, 3),
    ], axis=0)
    return tuple(int(x) for x in np.median(pixels, axis=0))


def erase_text(pil: Image.Image, min_conf: float = 0.5) -> tuple[Image.Image, int]:
    """OCR 检测文字框，用边框中位色填充。返回 (图, 擦除框数)。"""
    arr = np.array(pil.convert("RGB"))
    try:
        result, _ = get_ocr()(arr)
    except Exception:
        return pil, 0
    if not result:
        return pil, 0
    fill = median_border_color(arr)
    h, w = arr.shape[:2]
    n = 0
    for item in result:
        # rapidocr 返回 (box, text, score)，box 是 4 个顶点
        box = item[0]
        score = item[2] if len(item) > 2 else 1.0
        try:
            score = float(score)   # rapidocr 某些版本返回字符串
        except (ValueError, TypeError):
            score = 1.0
        if score < min_conf:
            continue
        pts = np.asarray(box, dtype=int)
        x1, y1 = int(pts[:, 0].min()), int(pts[:, 1].min())
        x2, y2 = int(pts[:, 0].max()), int(pts[:, 1].max())
        # 太小的高频噪点不处理；太大的框（>60%画面）可能是误检，也不处理
        area = (x2 - x1) * (y2 - y1)
        if area < 40 or area > w * h * 0.6:
            continue
        x1, y1 = max(0, x1 - 2), max(0, y1 - 2)
        x2, y2 = min(w, x2 + 2), min(h, y2 + 2)
        arr[y1:y2, x1:x2] = fill
        n += 1
    return Image.fromarray(arr), n


def crop_subject(pil: Image.Image, pad_ratio: float = 0.04) -> Image.Image:
    """边缘密度找主体外接框。失败则中心裁 72%。"""
    import cv2
    arr = np.array(pil.convert("RGB"))
    h, w = arr.shape[:2]
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    # 边缘密度：Canny 后按行列统计边缘像素，找连续高密度区间
    edges = cv2.Canny(gray, 60, 160)
    rows = (edges > 0).sum(axis=1)
    cols = (edges > 0).sum(axis=0)
    thr_r, thr_c = max(2, rows.max() * 0.12), max(2, cols.max() * 0.12)
    ys = np.where(rows >= thr_r)[0]
    xs = np.where(cols >= thr_c)[0]
    if len(ys) < 8 or len(xs) < 8:
        return center_crop(pil, 0.72)
    y1, y2 = int(ys.min()), int(ys.max())
    x1, x2 = int(xs.min()), int(xs.max())
    bh, bw = y2 - y1, x2 - x1
    # 外接框太小（<25%画面）多半是误检，退回中心裁
    if bh < h * 0.25 or bw < w * 0.25:
        return center_crop(pil, 0.72)
    pad = int(max(bh, bw) * pad_ratio)
    y1, y2 = max(0, y1 - pad), min(h, y2 + pad)
    x1, x2 = max(0, x1 - pad), min(w, x2 + pad)
    return pil.crop((x1, y1, x2, y2)).convert("RGB")


def center_crop(pil: Image.Image, ratio: float = 0.72) -> Image.Image:
    w, h = pil.size
    n = int(min(w, h) * ratio)
    x1, y1 = (w - n) // 2, (h - n) // 2
    return pil.crop((x1, y1, x1 + n, y1 + n)).convert("RGB")


def clean_product_image(pil: Image.Image, mode: str = "auto",
                        erase: bool = True) -> Image.Image:
    """完整预处理：去文字 → 裁主体。mode: auto(边缘) / center(中心72%)。"""
    if erase:
        pil, _ = erase_text(pil)
    if mode == "center":
        return center_crop(pil, 0.72)
    return crop_subject(pil)
