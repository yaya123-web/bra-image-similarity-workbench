# -*- coding: utf-8 -*-
"""按运营给的清单补充判据：纹理 + 颜色，能不能把「同款换标」和「同品类不同款」分开

运营 2026-12-07 给的清单把「该比什么」和「该忽略什么」分得很清楚：

    款式本体特征（该比）        干扰项（该忽略）
    杯型轮廓                    拍摄角度
    肩带结构                    模特与姿势
    背部设计                    背景与光线
    面料与纹理                  促销贴片
    局部细节（鸡心位/侧翼/钢圈）  品牌水印
    颜色与图案                  主图张数/顺序

现在的四区 CLIP 编码把「干扰项」几乎全吃进去了：
模特脸、背景、光线、水印都在画面里，而「面料与纹理」「颜色」反而没有独立维度。

本脚本验证两路轻量特征（不需要重建 CLIP 索引）：
    LBP 纹理直方图   —— 对蕾丝/光面/网纱/提花敏感，对颜色和光照不敏感
    HSV 颜色直方图   —— 纯色/印花/拼色区分

并测三种融合方式，看能不能在现有结构分之上把间隔拉开。

样本
----
    正：最新批次判的 14 条疑似同款（已逐组看图确认 14/14 同款换标）
    负：运营标注的 4 组不同款 + 之前确认过的「俞兆林 vs 古今」+ 线上 s1<0.88 抽 15 条
"""
from __future__ import annotations

import io
import json
import random
import re
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import sys
sys.path.insert(0, ".")
import server  # noqa: E402

server._conn.set(server._new_conn())

CACHE = Path("calibration/patch_cache")
CLIPDIR = Path(r"C:\Users\HZ\.workbuddy\clipboard-images")

# 与 build_index.PARTS 一致
PARTS = {
    "肩带": (0.10, 0.44, 0.15, 0.85),
    "罩杯": (0.28, 0.76, 0.12, 0.88),
    "下扒": (0.55, 0.84, 0.15, 0.85),
    "前中": (0.30, 0.62, 0.34, 0.66),
}


def grab(url):
    if not url:
        return None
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
        im.save(p, quality=90)
        return im
    except Exception:
        return None


def strip_caption(im):
    im = im.copy()
    w, h = im.size
    st = np.array(im.crop((0, 0, w, max(1, int(h * 0.08)))).convert("RGB")).reshape(-1, 3)
    bg = tuple(int(v) for v in np.median(st, axis=0))
    ImageDraw.Draw(im).rectangle((0, int(h * 0.78), w, h), fill=bg)
    return im


def prepare(src):
    if isinstance(src, (bytes, bytearray)):
        im = Image.open(io.BytesIO(src))
    elif isinstance(src, (str, Path)):
        im = Image.open(src)
    else:
        im = src
    im = im.convert("RGB")
    g = im.convert("L")
    w, h = g.size
    px = g.load()
    left, right, top, bottom = w, 0, h, 0
    step = max(1, min(w, h) // 200)
    for y in range(0, h, step):
        for x in range(0, w, step):
            if px[x, y] < 230:
                left, right = min(left, x), max(right, x)
                top, bottom = min(top, y), max(bottom, y)
    if right > left and bottom > top:
        mx, my = int((right - left) * 0.04), int((bottom - top) * 0.04)
        im = im.crop((max(0, left - mx), max(0, top - my), min(w, right + mx), min(h, bottom + my)))
    if max(im.size) > 1200:
        im.thumbnail((1200, 1200), Image.LANCZOS)
    return strip_caption(im)


def region(im, name, size=128):
    w, h = im.size
    y1, y2, x1, x2 = PARTS[name]
    c = im.crop((int(w * x1), int(h * y1), int(w * x2), int(h * y2)))
    return c.resize((size, size), Image.BILINEAR)


# ---------- LBP 纹理 ----------
_LBP_OFF = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]


def lbp_hist(im: Image.Image, bins: int = 32) -> np.ndarray:
    """8 邻域 LBP 直方图（uniform 折叠到 32 桶）。

    只比较像素相对大小，所以对颜色、整体亮度不敏感 —— 这正是要的：
    「蕾丝 vs 光面 vs 网纱」的差异是局部纹理模式，不是颜色。
    """
    g = np.asarray(im.convert("L"), dtype=np.int16)
    h, w = g.shape
    c = g[1:-1, 1:-1]
    code = np.zeros_like(c, dtype=np.int32)
    for i, (dy, dx) in enumerate(_LBP_OFF):
        nb = g[1 + dy:h - 1 + dy, 1 + dx:w - 1 + dx]
        code |= (nb >= c).astype(np.int32) << i
    # 折叠：统计 0/1 跳变数，>2 的归到一个桶（uniform LBP）
    bits = ((code[:, :, None] >> np.arange(8)) & 1).astype(np.int8)
    trans = np.abs(np.diff(np.concatenate([bits, bits[:, :, :1]], axis=2), axis=2)).sum(axis=2)
    uni = np.where(trans <= 2, code, 256)
    hist, _ = np.histogram(uni, bins=bins, range=(0, 257))
    hist = hist.astype(np.float32)
    return hist / (hist.sum() + 1e-8)


# ---------- HSV 颜色 ----------
def rgb_to_hsv_arr(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32) / 255.0
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx, mn = a.max(-1), a.min(-1)
    df = mx - mn + 1e-8
    hh = np.zeros_like(mx)
    m = (mx == r)
    hh[m] = ((g - b)[m] / df[m]) % 6
    m = (mx == g) & ~(mx == r)
    hh[m] = ((b - r)[m] / df[m]) + 2
    m = (mx == b) & ~(mx == r) & ~(mx == g)
    hh[m] = ((r - g)[m] / df[m]) + 4
    hh = hh * 60.0
    s = np.where(mx > 0, df / (mx + 1e-8), 0)
    return np.stack([hh, s, mx], axis=-1)


def color_hist(im: Image.Image, bins=(12, 4, 4)) -> np.ndarray:
    """HSV 联合直方图。低饱和（白/灰/黑）单独归一到 H=0，避免噪声色相。"""
    a = np.asarray(im.resize((96, 96), Image.BILINEAR), dtype=np.uint8)
    hsv = rgb_to_hsv_arr(a)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    hq = np.where(s < 0.15, 0, (h / 360.0 * bins[0]).astype(np.int32) % bins[0])
    sq = np.minimum((s * bins[1]).astype(np.int32), bins[1] - 1)
    vq = np.minimum((v * bins[2]).astype(np.int32), bins[2] - 1)
    idx = (hq * bins[1] + sq) * bins[2] + vq
    hist, _ = np.histogram(idx, bins=bins[0] * bins[1] * bins[2],
                           range=(0, bins[0] * bins[1] * bins[2]))
    hist = hist.astype(np.float32)
    return hist / (hist.sum() + 1e-8)


def hist_sim(a: np.ndarray, b: np.ndarray) -> float:
    """直方图交集（对尺度不敏感，比余弦更稳）"""
    return float(np.minimum(a, b).sum())


# ---------- 取样本 ----------
run = server.scalar("SELECT run_id FROM yingd.selection_opportunities ORDER BY id DESC LIMIT 1")
pos_rows = server.rows("""SELECT market_img_url a, own_best_img_url b FROM yingd.selection_opportunities
                          WHERE run_id=%s AND opportunity_type='already_covered'""", (run,))
neg_auto = server.rows("""SELECT market_img_url a, own_best_img_url b FROM yingd.selection_opportunities
                          WHERE run_id=%s AND own_best_score < 0.88 ORDER BY RAND() LIMIT 15""", (run,))
print(f"批次 {run}  正 {len(pos_rows)}  负(线上低分) {len(neg_auto)}")

ANNO_NEG = [
    (CLIPDIR / "clipboard-2026-12-06T02-26-56-883Z-ae6733c8.jpg",
     CLIPDIR / "clipboard-2026-12-06T02-26-56-884Z-af575a26.jpg", "猫人灰三角-都市丽人波浪"),
    (CLIPDIR / "clipboard-2026-12-06T02-26-56-884Z-9e776e3f.jpg",
     CLIPDIR / "clipboard-2026-12-06T02-26-56-885Z-8fddf505.jpg", "粉底液平铺-猫人针织平铺"),
    (CLIPDIR / "clipboard-2026-12-06T05-03-00-679Z-cdc6e74e.jpg",
     CLIPDIR / "clipboard-2026-12-06T05-03-00-680Z-0716f6c7.jpg", "草本初色抹胸-古今细吊带"),
    (CLIPDIR / "clipboard-2026-12-06T05-03-00-681Z-f540079b.jpg",
     CLIPDIR / "clipboard-2026-12-06T05-03-00-682Z-ba81558e.jpg", "奶糖派睡眠-猫人哺乳"),
]

# 之前确认过的「俞兆林 96% 但不同款」
hard = server.one("""SELECT market_img_url a, own_best_img_url b FROM yingd.selection_opportunities
                     WHERE own_best_source_key='1075624040426' AND market_shop_name LIKE %s
                     ORDER BY id DESC LIMIT 1""", ("%俞兆林%",))

data = []
for r in pos_rows:
    a, b = grab(r["a"]), grab(r["b"])
    if a and b:
        data.append(("同款", prepare(a), prepare(b), "线上"))
for r in neg_auto:
    a, b = grab(r["a"]), grab(r["b"])
    if a and b:
        data.append(("不同款", prepare(a), prepare(b), "线上低分"))
for pa, pb, tag in ANNO_NEG:
    if pa.exists() and pb.exists():
        data.append(("不同款", prepare(pa), prepare(pb), "标注:" + tag))
if hard:
    a, b = grab(hard["a"]), grab(hard["b"])
    if a and b:
        data.append(("不同款", prepare(a), prepare(b), "标注:俞兆林96%"))

print(f"可用对 {len(data)}：正 {sum(1 for d in data if d[0]=='同款')}，"
      f"负 {sum(1 for d in data if d[0]=='不同款')}")

CUP = "罩杯"


def feats(im):
    cup = region(im, CUP, 128)
    return lbp_hist(cup), color_hist(im, bins=(12, 4, 4))


print("算纹理/颜色特征…")
rows = []
for label, a, b, tag in data:
    la, ca = feats(a)
    lb, cb = feats(b)
    rows.append({"label": label, "tag": tag,
                 "tex": hist_sim(la, lb), "col": hist_sim(ca, cb)})

json.dump(rows, open("calibration/tex_color_probe.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)

pos = [r for r in rows if r["label"] == "同款"]
neg = [r for r in rows if r["label"] == "不同款"]


def rep(name, getter):
    p = np.array([getter(r) for r in pos])
    n = np.array([getter(r) for r in neg])
    # AUC
    allv = np.concatenate([p, n])
    order = np.argsort(allv)
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    auc = (ranks[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))
    print(f"{name:<16} 同款中位 {np.median(p):.4f} min {p.min():.4f} | "
          f"不同款中位 {np.median(n):.4f} max {n.max():.4f} | "
          f"间隔 {np.median(p) - np.median(n):+.4f}  AUC {auc:.4f}")
    return np.median(p) - np.median(n), auc


print("\n=== 单独一路 ===")
rep("LBP 纹理", lambda r: r["tex"])
rep("HSV 颜色", lambda r: r["col"])

print("\n=== 融合（纹理为主，颜色为辅，颜色不做否决）===")
for w in (0.6, 0.7, 0.8, 0.9, 1.0):
    print(f"  tex*{w:.1f} + col*{1-w:.1f}: ", end="")
    rep("", lambda r, w=w: w * r["tex"] + (1 - w) * r["col"])

print("\n=== 明细 ===")
print(f"{'真实':<6}{'来源':<26}{'纹理':>8}{'颜色':>8}")
for r in rows:
    print(f"{r['label']:<6}{r['tag'][:24]:<26}{r['tex']:>8.4f}{r['col']:>8.4f}")
