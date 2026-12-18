# -*- coding: utf-8 -*-
"""SAM2 主体分割（点提示，不训练）。

运营方案 Step 2：SAM2 用点提示（图中心 + 几个采样点）就够，输出二值 mask 与轮廓，
后面算「包边环带」用。之前用「背景色阈值 + bbox」近似，环带混进背景/阴影/皮肤，
包边特征的 AUC 只有 0.63；换成真 mask 再测。
"""
from __future__ import annotations

import numpy as np
from PIL import Image

MODEL_DIR = r"C:\Users\HZ\.cache\modelscope\models\facebook--sam2.1-hiera-tiny\snapshots\master"


class SamMasker:
    def __init__(self, path: str = MODEL_DIR, threads: int = 8):
        import torch
        from transformers import Sam2Model, Sam2Processor
        torch.set_num_threads(threads)
        self.torch = torch
        self.proc = Sam2Processor.from_pretrained(path)
        self.model = Sam2Model.from_pretrained(path).eval()

    def mask(self, im: Image.Image) -> np.ndarray:
        """返回与 im 同尺寸的 bool mask（主体 = True）。

        transformers 的 Sam2 直接输出 256x256 的 logits（没有 reshaped_input_sizes），
        所以拿 best-iou 的那张后自己 resize 回原图尺寸。
        """
        torch = self.torch
        w, h = im.size
        pts = [[[w * 0.50, h * 0.50]],
               [[w * 0.50, h * 0.50], [w * 0.35, h * 0.45], [w * 0.65, h * 0.45],
                [w * 0.50, h * 0.68], [w * 0.50, h * 0.30]]]
        best = None
        for p in pts:
            inputs = self.proc(images=im, input_points=[[p]],
                               input_labels=[[[1] * len(p)]], return_tensors="pt")
            with torch.no_grad():
                out = self.model(**inputs, multimask_output=True)
            iou = out.iou_scores.reshape(-1)
            k = int(iou.argmax())
            m = out.pred_masks[0].reshape(-1, *out.pred_masks.shape[-2:])[k]
            score = float(iou[k])
            if best is None or score > best[0]:
                best = (score, m)
        m = best[1]
        mi = Image.fromarray((m.numpy() > 0).astype("uint8") * 255).resize((w, h), Image.NEAREST)
        return np.asarray(mi) > 127


def largest_cc(m: np.ndarray) -> np.ndarray:
    from scipy import ndimage
    lab, n = ndimage.label(m)
    if n <= 1:
        return m
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    return lab == (int(np.argmax(sizes)) + 1)


def fill_holes(m: np.ndarray) -> np.ndarray:
    from scipy import ndimage
    return ndimage.binary_fill_holes(m)
