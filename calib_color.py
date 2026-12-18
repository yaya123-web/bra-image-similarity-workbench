# -*- coding: utf-8 -*-
"""验证颜色维度：用户指出的「草本初色米色 vs 猫人深棕」为什么没被判成不同款

背景：运营 2026-12-07 给的清单里「颜色与图案：纯色/印花/拼色」是款式本体特征。
我此前测「颜色融合有害」就没用它（同款不同色会被拉低），只当展示。
但这次的反例说明：**颜色差到一定程度，就是不同款的强证据**。

要回答的问题：
1. 这条（草本初色体育课 vs 猫人软支撑）的三路分数各是多少
2. 在用户判过的 23 条样本上，颜色单独有没有判别力
3. 能不能用「结构分不够高时，颜色必须对得上」这种条件否决

颜色用 HSV 直方图交集（与 calib_texture.py 一致）。
"""
from __future__ import annotations

import io
import json
import re
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

import sys
sys.path.insert(0, ".")
import server  # noqa: E402

server._conn.set(server._new_conn())

CACHE = Path("calibration/patch_cache")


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


def color_sim(a, b):
    return float(np.minimum(color_hist(a), color_hist(b)).sum())


idx = server.load_index()
keys = idx["keys"]
pos = {(k.get("source_type"), str(k.get("source_key"))): i for i, k in enumerate(keys)}
V, tex = idx["vectors"], idx["texture"]


def clip_tex(i, j):
    clip = float(np.mean([float(np.dot(V[i][a * 512:(a + 1) * 512], V[j][a * 512:(a + 1) * 512]))
                          for a in range(4)]))
    return clip, float(np.minimum(tex[i], tex[j]).sum())


run = server.scalar("SELECT run_id FROM yingd.selection_opportunities ORDER BY id DESC LIMIT 1")

# ---------- 1. 用户指出的那条 ----------
print("=== 用户指出的那条（草本初色体育课 vs 猫人软支撑）===")
target = server.one(
    """SELECT market_source_type t, market_source_key k, market_shop_name sh, market_title mt,
              market_img_url mi, own_best_source_key ok, own_best_title ot, own_best_img_url oi,
              own_best_score s, match_level lv, opportunity_type op
       FROM yingd.selection_opportunities
       WHERE run_id=%s AND market_shop_name LIKE %s AND own_best_score BETWEEN 0.92 AND 0.935
       ORDER BY own_best_score DESC LIMIT 1""", (run, "%草本初色%"))
if target:
    i = pos.get((target["t"], str(target["k"])))
    j = pos.get(("ods", str(target["ok"])))
    a, b = grab(target["mi"]), grab(target["oi"])
    c, t = clip_tex(i, j) if i is not None and j is not None else (None, None)
    col = color_sim(a, b) if a and b else None
    print(f"  综合 {float(target['s']):.4f}  档位 {target['lv']} / {target['op']}")
    print(f"  结构 {c:.4f}   纹理 {t:.4f}   颜色 {col:.4f}" if c is not None else "  索引缺图")
    print(f"  市: {str(target['mt'])[:44]}")
    print(f"  我店: {str(target['ot'])[:44]}")

# ---------- 2. 校准集上的颜色判别力 ----------
print("\n=== 用户判过的 23 条：三路分数 ===")
rows = json.load(open("shots/judged_21.json", encoding="utf-8"))
extra = server.rows(
    """SELECT pair_key, verdict, score FROM yingd.selection_calib_pairs
       WHERE owner_id=%s AND verdict IS NOT NULL AND score IS NOT NULL""", ("u_local",))
seen = {r["pk"] for r in rows}
for e in extra:
    if e["pair_key"] not in seen:
        rows.append({"pk": e["pair_key"], "v": e["verdict"], "s": float(e["score"]), "n": 0})

out = []
print(f"{'#':>3}{'判定':>5}{'综合':>8}{'结构':>8}{'纹理':>8}{'颜色':>8}")
for r in rows:
    left, right = r["pk"].split("|")
    t, k = left.split(":", 1)
    i = pos.get((t, str(k)))
    j = pos.get(("ods", str(right)))
    if i is None or j is None:
        print(f"{str(r.get('n','-')):>3}  索引缺图")
        continue
    c, tx = clip_tex(i, j)
    ki, kj = keys[i], keys[j]
    a, b = grab(ki.get("img_url")), grab(kj.get("img_url"))
    col = color_sim(a, b) if a and b else 0.0
    out.append((r["v"], r["s"], c, tx, col))
    print(f"{str(r.get('n','-')):>3}{r['v']:>5}{r['s']*100:>7.1f}%{c*100:>7.1f}%{tx*100:>7.1f}%{col*100:>7.1f}%")

P = [x for x in out if x[0] == "same"]
N = [x for x in out if x[0] != "same"]


def auc(a, b):
    allv = np.concatenate([a, b])
    order = np.argsort(allv)
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    return (ranks[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))


print("\n=== 各路的判别力（23 条）===")
for name, k in (("结构", 2), ("纹理", 3), ("颜色", 4)):
    p = np.array([x[k] for x in P])
    n = np.array([x[k] for x in N])
    ov = "重叠" if p.min() <= n.max() else "可分"
    print(f"  {name:<4} 同款 min {p.min()*100:5.1f}%  不同款 max {n.max()*100:5.1f}%  "
          f"间隔 {(p.min()-n.max())*100:+5.1f}  AUC {auc(p, n):.4f}  {ov}")

print("\n=== 条件否决：结构分不够高时，颜色必须对得上 ===")
print(f"{'结构线':>7}{'颜色线':>7}{'准确率':>8}{'precision':>10}{'recall':>8}")
best = None
for cl in (0.96, 0.955, 0.95, 0.945, 0.94):
    for co in (0.30, 0.40, 0.50, 0.60):
        tp = sum(1 for v, s, c, t, col in out if v == "same" and (c >= cl or col >= co))
        fp = sum(1 for v, s, c, t, col in out if v != "same" and (c >= cl or col >= co))
        fn = len(P) - tp
        acc = (tp + (len(N) - fp)) / len(out)
        prec = tp / (tp + fp) if tp + fp else 0
        rec = tp / len(P) if P else 0
        print(f"{cl:>7.3f}{co:>7.2f}{acc*100:>7.1f}%{prec*100:>9.1f}%{rec*100:>7.1f}%")
        if best is None or (acc, prec) > best[:2]:
            best = (acc, prec, cl, co, rec)
print(f"\n最优：结构线 {best[2]:.3f} / 颜色线 {best[3]:.2f}  准确率 {best[0]*100:.1f}% "
      f"precision {best[1]*100:.1f}% recall {best[4]*100:.1f}%")
