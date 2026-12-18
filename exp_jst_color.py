# -*- coding: utf-8 -*-
"""在 555 对聚水潭标注上，测「纯结构分 + 颜色(HSV)」叠加是否比纯结构更好。只读实验。"""
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pymysql
from sklearn.metrics import roc_auc_score

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import server as S  # noqa: E402

IDX = BASE / "image_index_dinov3_ft_v3"
keys = json.loads((IDX / "keys.json").read_text(encoding="utf-8"))
V = np.load(IDX / "vectors.npy")
pos = {}
jbs = {}
for i, k in enumerate(keys):
    pos.setdefault((k.get("source_type"), str(k.get("source_key"))), i)
    if k.get("source_type") == "jst":
        jbs.setdefault(str(k.get("style_code")), []).append(i)


def fetch(url):
    import urllib.request
    from urllib.parse import quote
    u = url.strip()
    if u.startswith("//"):
        u = "https:" + u
    req = urllib.request.Request(quote(u, safe=":/?&=%#+@!$'()*,;~"),
                                 headers={"User-Agent": "Mozilla/5.0", "Referer": "https://www.taobao.com/"})
    for _ in range(2):
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.read()
        except Exception:
            time.sleep(0.2)
    return None


def color_feat(url):
    """中心裁掉边缘 20%（每边 10%）→ HSV 颜色直方图特征（L2 归一化）。"""
    data = fetch(url)
    if not data:
        return None
    arr = np.frombuffer(data, np.uint8)
    im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if im is None:
        return None
    h, w = im.shape[:2]
    im = im[int(h * 0.1):max(int(h * 0.9), int(h * 0.1) + 1), int(w * 0.1):max(int(w * 0.9), int(w * 0.1) + 1)]
    im = cv2.resize(im, (96, 96))
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype(np.float32)
    H, Sat, Val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mask = (Sat > 50) & (Val > 40)
    if mask.sum() == 0:
        return None
    hh = np.histogram(H[mask], bins=12, range=(0, 180), weights=Sat[mask])[0]
    hh = hh / (hh.sum() + 1e-6)
    ss = np.histogram(Sat[mask], bins=3, range=(0, 256))[0]
    ss = ss / (ss.sum() + 1e-6)
    gray = float((~mask).mean())
    feat = np.concatenate([hh, ss, [gray, float(mask.mean()), float(Val.mean() / 255.0)]]).astype("float32")
    n = np.linalg.norm(feat)
    return feat / (n + 1e-6)


my = S.CFG["mysql"]
conn = pymysql.connect(host=my["host"], port=int(my.get("port", 3306)), user=my["user"],
                       password=my["password"], charset="utf8mb4",
                       cursorclass=pymysql.cursors.DictCursor)
with conn.cursor() as cur:
    cur.execute("""SELECT pair_key, verdict FROM yingd.selection_calib_pairs
                   WHERE verdict IN ('same','diff') AND pair_key LIKE '%|jst:%'""")
    rows = cur.fetchall()
conn.close()

# 收集需要算颜色特征的图片 URL
urls = {}
pairs = []
for r in rows:
    pk = r["pair_key"]
    st, sk = pk.split("|")[0].split(":", 1)
    style = pk.split("|", 1)[1].split(":", 1)[1]
    mi = pos.get((st, str(sk)))
    mc = jbs.get(style, [])
    if mi is None or not mc:
        continue
    pairs.append((mi, mc, 1 if r["verdict"] == "same" else 0))
    urls[keys[mi]["img_url"]] = None
    for j in mc:
        urls[keys[j]["img_url"]] = None
print("pairs", len(pairs), "unique urls", len(urls), flush=True)

t0 = time.time()
url_list = list(urls)
with ThreadPoolExecutor(max_workers=16) as ex:
    feats = list(ex.map(color_feat, url_list))
cf = {u: f for u, f in zip(url_list, feats) if f is not None}
print("color feats ok", len(cf), "/", len(url_list), "in %.0fs" % (time.time() - t0), flush=True)

y, base, color_only = [], [], []
recs = []
for mi, mc, yy in pairs:
    fm = cf.get(keys[mi]["img_url"])
    best_clip, best_col = -1.0, -1.0
    cand_cols = []
    for j in mc:
        c = float(V[mi] @ V[j])
        best_clip = max(best_clip, c)
        fj = cf.get(keys[j]["img_url"])
        if fm is not None and fj is not None:
            cs = float(fm @ fj)
            cand_cols.append((c, cs))
    y.append(yy)
    base.append(best_clip)
    recs.append(cand_cols)
y = np.array(y)
base = np.array(base)
print("pure structure AUC %.4f (n=%d same=%d)" % (roc_auc_score(y, base), len(y), y.sum()))
print("coverage color pairs:", sum(1 for r in recs if r), "/", len(recs))
for w in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4):
    sc = []
    for b, cands in zip(base, recs):
        if not cands:
            sc.append(b)
        else:
            sc.append(max((1 - w) * c + w * cs for c, cs in cands))
    print("  struct %.2f + color %.2f -> AUC %.4f" % (1 - w, w, roc_auc_score(y, np.array(sc))))
# 颜色单维 AUC（取候选最大）
sc_col = [max([cs for _, cs in c], default=0) for c in recs]
print("color-only AUC %.4f" % roc_auc_score(y, np.array(sc_col)))
