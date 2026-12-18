# -*- coding: utf-8 -*-
"""A方案：人体解析抠出上身衣物，验证能否去掉模特/文字干扰。

用 SegFormer-b0 human-parsing（18类），取 Upper-clothes 区域。
注意：内衣穿在里面，可能被归 Upper-clothes 或 Background——这正是要验证的。
"""
from __future__ import annotations
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import numpy as np
from PIL import Image
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
import torch

MODEL = "matei-dorian/segformer-b0-finetuned-human-parsing"
_proc = _model = None

UPPER = 4   # Upper-clothes


def get_model():
    global _proc, _model
    if _model is None:
        # 该仓库没传 preprocessor_config.json，手动构造（SegFormer 标准参数）
        _proc = SegformerImageProcessor(
            do_resize=True, size={"height": 512, "width": 512},
            do_rescale=True, rescale_factor=1/255.0,
            do_normalize=True,
            image_mean=[0.485, 0.456, 0.406], image_std=[0.229, 0.224, 0.225])
        _model = SegformerForSemanticSegmentation.from_pretrained(MODEL, local_files_only=True).eval()
    return _proc, _model


def parse(im: Image.Image) -> np.ndarray:
    """返回每像素类别 id 的 mask。"""
    proc, model = get_model()
    with torch.no_grad():
        x = proc(images=[im.convert("RGB")], return_tensors="pt")
        out = model(**x).logits
        up = torch.nn.functional.interpolate(out, size=im.size[::-1], mode="bilinear", align_corners=False)
    return up.argmax(dim=1)[0].numpy()


def crop_chest(im: Image.Image, mask: np.ndarray) -> Image.Image:
    """定位胸部区域：Upper-clothes 的中上部中心块。
    通用解析只有 Upper-clothes 一类（罩衫+内衣混在一起），
    所以再按位置裁出胸衣主体——大幅减少文字/背景，保留杯型结构。
    """
    ys, xs = np.where(mask == UPPER)
    if len(ys) < 100:
        return im
    h, w = mask.shape
    ymin, ymax = ys.min(), ys.max()
    # 胸衣在上身区域的中上部：纵向取 0%~45%，横向居中取 60%
    cy1 = max(0, int(ymin))
    cy2 = min(h, int(ymin + (ymax - ymin) * 0.45))
    cx1, cx2 = int(w * 0.20), int(w * 0.80)
    return im.crop((cx1, cy1, cx2, cy2)).convert("RGB")


def crop_clothes(im: Image.Image, mask: np.ndarray, pad: float = 0.08) -> Image.Image:
    return crop_chest(im, mask)


if __name__ == "__main__":
    src = "C:/Users/HZ/.workbuddy/clipboard-images/clipboard-2026-12-12T01-35-59-429Z-8fbf148c.jpg"
    im = Image.open(src).convert("RGB")
    print("原图", im.size)
    mask = parse(im)
    vals, cnt = np.unique(mask, return_counts=True)
    print("解析出的类别占比:")
    for v, c in sorted(zip(vals, cnt), key=lambda x: -x[1])[:8]:
        if c / mask.size > 0.005:
            print(f"  {v} = {c/mask.size:.1%}")
    out = crop_clothes(im, mask)
    out.save("shots/seg_upper.jpg", quality=90)
    print("抠图结果", out.size, "→ shots/seg_upper.jpg")
