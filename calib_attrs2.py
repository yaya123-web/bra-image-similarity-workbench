# -*- coding: utf-8 -*-
"""第二轮：提示词改成「画面描述」而不是类别名词，并检查每个维度的预测分布有没有塌缩。

第一轮的问题：
    1. 提示词太像关键词（"一件宽肩带的内衣"），中文 CLIP 对宽/细这种形容词要靠具体画面才分得开
    2. "背型=无扣套头"被大量输出，怀疑塌缩到单一类别
    3. 单条 prompt 对措辞太敏感 → 每个标签用 2 条不同的说法取平均
    4. 只看 AUC 不够，还得看「结构一致度」和「图分」组合起来能不能超过图分单用
"""
from __future__ import annotations

import io
import json
import os
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

MODEL = "OFA-Sys/chinese-clip-vit-base-patch16"
CLIPDIR = Path(r"C:\Users\HZ\.workbuddy\clipboard-images")
CACHE = Path("calibration/patch_cache")

USER6 = [
    CLIPDIR / "clipboard-2026-12-06T02-26-56-881Z-558a1015.jpg",
    CLIPDIR / "clipboard-2026-12-06T02-26-56-883Z-60537eec.jpg",
    CLIPDIR / "clipboard-2026-12-06T02-26-56-883Z-ae6733c8.jpg",
    CLIPDIR / "clipboard-2026-12-06T02-26-56-884Z-af575a26.jpg",
    CLIPDIR / "clipboard-2026-12-06T02-26-56-884Z-9e776e3f.jpg",
    CLIPDIR / "clipboard-2026-12-06T02-26-56-885Z-8fddf505.jpg",
]
USER_NAMES = ["图1 猫人2件装 小胸聚拢", "图2 猫人2件装 轻薄透气", "图3 猫人 灰色三角杯",
              "图4 都市丽人 V型波浪边", "图5 粉底液 光面平铺", "图6 猫人 针织点胶平铺"]
USER_LABELS = {(0, 1): 1, (2, 3): 0, (4, 5): 0}

# 每个标签配 2 条不同说法，取均值，降低对单句措辞的敏感
DIMS = {
    "肩带": {
        "细肩带": ["内衣的肩带又细又窄，像两根细细的带子",
                 "细带子做的肩带，肩带宽度很窄"],
        "宽肩带": ["内衣的肩带很宽很厚，像两条宽布条",
                 "宽肩带设计，肩膀上的带子明显很宽"],
        "无肩带": ["抹胸式内衣，肩膀和锁骨处没有任何带子",
                 "没有肩带的抹胸，靠一圈布裹住胸部"],
        "交叉肩带": ["内衣的肩带在背后交叉成X形",
                  "露背内衣，肩带交叉在背部"],
        "背心式": ["背心式内衣，肩部和后背连成一大片布料，看不出独立肩带",
                 "像小背心一样的内衣，整片布料包住后背"],
    },
    "杯型": {
        "三角杯": ["三角杯内衣，罩杯是尖尖的三角形，覆盖面积很小",
                 "三角形的薄杯，只盖住胸前一小块"],
        "半杯": ["半杯内衣，罩杯只有胸部一半高度，上缘是平的",
               "半罩杯，罩杯低矮只托住下半部分"],
        "四分之三杯": ["四分之三杯内衣，罩杯包住大部分但露出上胸缘",
                   "罩杯较高，包住胸部但上缘有开口"],
        "全罩杯": ["全罩杯内衣，罩杯又大又圆，把整个胸部完全包住",
                "全包覆罩杯，罩杯面积很大盖住整片胸"],
        "一片式模杯": ["一片式光面模杯，罩杯是整块海绵压成的光滑半球",
                   "无痕一体成型罩杯，表面光滑没有分割线"],
    },
    "杯口形状": {
        "深V杯口": ["杯口开成很深的V字，领口低",
                 "深V形领口的内衣，杯口呈尖V"],
        "圆润杯口": ["杯口是圆润的弧线，边缘平滑",
                 "罩杯边缘圆滑弯曲，没有棱角"],
        "波浪花边杯口": ["杯口有一圈波浪形的花边",
                   "罩杯边缘是波浪状的蕾丝花边"],
        "平直杯口": ["杯口平直像一字线",
                 "罩杯上缘一条直线横过去"],
    },
    "承托": {
        "有钢圈": ["内衣罩杯下方有硬硬的钢圈托着",
                "带钢圈的内衣，罩杯底部有一圈硬的弧形金属"],
        "软支撑": ["没有钢圈但有条软软的支撑条托住胸部",
                "软支撑结构，罩杯下面是一条柔软的托条"],
        "无钢圈无支撑": ["很薄的软杯内衣，罩杯下面没有任何硬支撑",
                   "无钢圈也没有支撑条，完全柔软的薄内衣"],
    },
    "面料": {
        "蕾丝": ["内衣表面布满蕾丝镂空花纹",
               "整件内衣是蕾丝花边做的，有很多镂空图案"],
        "光面无痕": ["内衣表面光滑平整，没有任何花纹和缝线",
                 "光面无痕面料，像第二层皮肤一样平滑"],
        "针织罗纹": ["内衣是针织面料，有一道道竖条罗纹纹理",
                 "罗纹针织布料，表面有细密的竖条纹"],
        "网纱": ["内衣是半透明的网纱材质，能透出肤色",
               "薄纱网眼面料，透明感强"],
    },
    "背型": {
        "后扣": ["内衣背后有几排挂钩，从后面扣上",
               "后背有排扣搭扣的内衣"],
        "前扣": ["内衣的扣子在胸前正中间，从前面扣",
               "前扣式内衣，扣子开在两只罩杯中间"],
        "无扣套头": ["内衣没有任何搭扣，直接套头穿进去",
                 "背心式没有挂钩，整件一体套头"],
    },
}

WEIGHTS = {"杯型": 0.30, "肩带": 0.25, "杯口形状": 0.18, "承托": 0.12, "面料": 0.08, "背型": 0.07}


def strip_caption(im: Image.Image) -> Image.Image:
    im = im.copy()
    w, h = im.size
    strip = np.array(im.crop((0, 0, w, max(1, int(h * 0.08)))).convert("RGB")).reshape(-1, 3)
    bg = tuple(int(v) for v in np.median(strip, axis=0))
    ImageDraw.Draw(im).rectangle((0, int(h * 0.78), w, h), fill=bg)
    return im


def bigrams(s):
    t = re.sub(r"[\s\W_]+", "", str(s or ""))
    return {t[i:i + 2] for i in range(len(t) - 1)} if len(t) >= 2 else set()


def dice(a, b):
    A, B = bigrams(a), bigrams(b)
    return 0.0 if not A or not B else 2 * len(A & B) / (len(A) + len(B))


def grab(url):
    key = re.sub(r"[^A-Za-z0-9]+", "_", url)[-90:]
    p = CACHE / (key + ".jpg")
    if p.exists():
        try:
            return Image.open(p).convert("RGB")
        except Exception:
            pass
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0",
                                                   "Referer": "https://item.taobao.com/"})
        data = urllib.request.urlopen(req, timeout=25).read()
        im = Image.open(io.BytesIO(data)).convert("RGB")
        im.save(p, quality=92)
        return im
    except Exception:
        return None


def main():
    import torch
    from transformers import ChineseCLIPModel, ChineseCLIPProcessor

    torch.set_num_threads(max(1, (os.cpu_count() or 4)))
    print("加载模型……")
    model = ChineseCLIPModel.from_pretrained(MODEL).eval()
    proc = ChineseCLIPProcessor.from_pretrained(MODEL)

    # 展开所有 prompt
    texts, index = [], []
    for dim, groups in DIMS.items():
        for label, sents in groups.items():
            for s in sents:
                texts.append(s)
                index.append((dim, label))
    with torch.no_grad():
        tin = proc(text=texts, return_tensors="pt", padding=True)
        tout = model.text_model(**tin)
        tf = model.text_projection(tout.last_hidden_state[:, 0, :])
        tf = tf / tf.norm(p=2, dim=-1, keepdim=True)
    T = tf.cpu().numpy()
    print(f"prompt {len(texts)} 条")

    # 每个 (dim,label) 的 prompt 下标
    label_idx = {}
    for n, (d, l) in enumerate(index):
        label_idx.setdefault((d, l), []).append(n)
    dim_labels = {d: list(DIMS[d].keys()) for d in DIMS}

    def img_feat(im):
        with torch.no_grad():
            inp = proc(images=[strip_caption(im)], return_tensors="pt")
            vis = model.vision_model(pixel_values=inp["pixel_values"])
            f = model.visual_projection(vis.pooler_output)
            f = f / f.norm(p=2, dim=-1, keepdim=True)
        return f.cpu().numpy()[0]

    def attrs(v):
        out = {}
        for d, labels in dim_labels.items():
            sc = {}
            for l in labels:
                sc[l] = float(np.mean(T[label_idx[(d, l)]] @ v))
            order = sorted(sc.values(), reverse=True)
            best = max(sc, key=sc.get)
            out[d] = (best, order[0], order[0] - order[1])
        return out

    def struct_sim(A, B):
        tot, det = 0.0, []
        for d, w in WEIGHTS.items():
            same = A[d][0] == B[d][0]
            tot += w if same else 0.0
            det.append((d, A[d][0], B[d][0], same))
        return tot, det

    pairs = []
    imgs6 = [Image.open(f).convert("RGB") for f in USER6]
    F6 = [img_feat(i) for i in imgs6]
    A6 = [attrs(v) for v in F6]

    print("\n===== 6 张图的属性识别（m=领先优势，<0.006 视为不确定）=====")
    for n, (nm, a) in enumerate(zip(USER_NAMES, A6), 1):
        row = "  ".join(f"{d}:{a[d][0]}{'?' if a[d][2] < 0.006 else ''}" for d in DIMS)
        print(f"  图{n} {nm:22s} {row}")

    print("\n===== 每个维度的预测分布（看有没有塌缩）=====")
    for d in DIMS:
        c = Counter(a[d][0] for a in A6)
        print(f"  {d:6s} {dict(c)}")

    for (i, j), lab in USER_LABELS.items():
        pairs.append((F6[i], F6[j], A6[i], A6[j], lab, f"运营标注 图{i+1}-图{j+1}"))

    sys.path.insert(0, '.')
    import server
    server._conn.set(server._new_conn())
    idx = server.load_index()
    keys, vecs = idx["keys"], idx["vectors"]
    own = [k for k, kk in enumerate(keys) if kk.get("source_type") == "ods"]
    mkt = [k for k, kk in enumerate(keys) if kk.get("source_type") in ("comp", "rank", "search")]
    S = vecs[mkt] @ vecs[own].T
    ownt = [keys[k].get("item_name") or "" for k in own]

    pos_pool, neg_pool = [], []
    for n, k in enumerate(mkt):
        t = keys[k].get("item_name") or ""
        if not t:
            continue
        c = int(np.argmax(S[n]))
        d = dice(t, ownt[c])
        rec = (k, own[c], float(S[n, c]), d)
        if d >= 0.85:
            pos_pool.append(rec)
        elif d < 0.30:
            neg_pool.append(rec)
    pos_pool.sort(key=lambda x: -x[3])
    for mi, oi, sc, d in pos_pool[:12]:
        a, b = grab(keys[mi]["img_url"]), grab(keys[oi]["img_url"])
        if a and b:
            fa, fb = img_feat(a), img_feat(b)
            pairs.append((fa, fb, attrs(fa), attrs(fb), 1, f"跨店同款 标题{d:.2f} 图分{sc:.3f}"))
    for mi, oi, sc, d in neg_pool[:12]:
        a, b = grab(keys[mi]["img_url"]), grab(keys[oi]["img_url"])
        if a and b:
            fa, fb = img_feat(a), img_feat(b)
            pairs.append((fa, fb, attrs(fa), attrs(fb), 0, f"跨店不同款 标题{d:.2f} 图分{sc:.3f}"))

    rows = []
    for fa, fb, A, B, lab, tag in pairs:
        ss, det = struct_sim(A, B)
        rows.append((tag, lab, float(fa @ fb), ss, det))

    print(f"\n\n{'样本':32s} {'真实':6s} {'图余弦':>8s} {'结构':>6s}  不一致维度")
    print("-" * 100)
    for tag, lab, ic, ss, det in rows:
        bad = "、".join(f"{d}" for d, a, b, same in det if not same)
        print(f"{tag[:32]:32s} {'同款' if lab else '不同款':6s} {ic:8.4f} {ss:6.3f}  {bad[:44]}")

    def auc(vals, labs):
        pos = [v for v, l in zip(vals, labs) if l == 1]
        neg = [v for v, l in zip(vals, labs) if l == 0]
        if not pos or not neg:
            return 0.5
        c = sum(1 for p in pos for q in neg if p > q) + 0.5 * sum(1 for p in pos for q in neg if p == q)
        return c / (len(pos) * len(neg))

    labs = [r[1] for r in rows]
    print("\n===== 判别力（标签为『标题极像/极不像』代理）=====")
    print(f"   图余弦      AUC {auc([r[2] for r in rows], labs):.3f}")
    print(f"   结构一致度  AUC {auc([r[3] for r in rows], labs):.3f}")
    for w in (0.2, 0.3, 0.4, 0.5, 0.6):
        combo = [(1 - w) * r[2] / 1.0 + w * r[3] for r in rows]
        print(f"   组合 w_struct={w:.1f}  AUC {auc(combo, labs):.3f}")

    print("\n===== 运营标注 3 组 =====")
    for tag, lab, ic, ss, det in rows:
        if tag.startswith("运营标注"):
            print(f"   {tag:18s} 真实{'同款' if lab else '不同款'}  图余弦 {ic:.4f}  结构 {ss:.3f}")

    json.dump([{"tag": t, "label": l, "img": c, "struct": s,
                "diff": [d for d, a, b, same in det if not same]} for t, l, c, s, det in rows],
              open("calibration/attrs_report2.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n已存 calibration/attrs_report2.json")


if __name__ == "__main__":
    main()
