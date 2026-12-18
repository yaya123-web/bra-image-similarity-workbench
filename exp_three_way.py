# -*- coding: utf-8 -*-
"""整图(结构+颜色) + 裁切结构 + LBP纹理 三路权重组合，在聚水潭 601 对标注上测 AUC。"""
import io
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pymysql
from PIL import Image
from sklearn.metrics import roc_auc_score

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import server as S  # noqa: E402
from build_index_dinov3 import DinoV3Encoder  # noqa: E402

IDX = BASE / "image_index_dinov3_ft_v3"
keys = json.loads((IDX / "keys.json").read_text(encoding="utf-8"))
V = np.load(IDX / "vectors.npy")
C = np.load(IDX / "color.npy")
T = np.load(IDX / "texture.npy")
pos, jbs = {}, {}
for i, k in enumerate(keys):
    pos.setdefault((k.get("source_type"), str(k.get("source_key"))), i)
    if k.get("source_type") == "jst":
        jbs.setdefault(str(k.get("style_code")), []).append(i)
CKPT = BASE / "finetuned_gpu_best_v3.pt"


def fetch(url):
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


def crop_img(data, frac=0.1):
    im = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = im.size
    return im.crop((int(w * frac), int(h * frac), int(w * (1 - frac)), int(h * (1 - frac)))).resize((224, 224))


enc = DinoV3Encoder("cpu", 8)
import torch  # noqa: E402
ck = torch.load(CKPT, map_location="cpu")
st = ck.get("state", ck) if isinstance(ck, dict) else ck
if st and not any(k.startswith("model.layer.") for k in list(st)[:50]):
    st = {(("model." + k) if k.startswith("layer.") else k): v for k, v in st.items()}
miss = enc.model.load_state_dict(st, strict=False)
print("ckpt loaded missing", len(miss[0]), flush=True)
for p in enc.model.parameters():
    p.requires_grad = False

my = S.CFG["mysql"]
conn = pymysql.connect(host=my["host"], port=int(my.get("port", 3306)), user=my["user"],
                       password=my["password"], charset="utf8mb4",
                       cursorclass=pymysql.cursors.DictCursor)
with conn.cursor() as cur:
    cur.execute("""SELECT pair_key, verdict FROM yingd.selection_calib_pairs
                   WHERE verdict IN ('same','diff') AND pair_key LIKE '%|jst:%'""")
    rows = cur.fetchall()
conn.close()

pairs, urls = [], {}
for r in rows:
    pk = r["pair_key"]
    st_, sk = pk.split("|")[0].split(":", 1)
    style = pk.split("|", 1)[1].split(":", 1)[1]
    mi = pos.get((st_, str(sk)))
    mc = jbs.get(style, [])
    if mi is None or not mc:
        continue
    pairs.append((mi, mc, 1 if r["verdict"] == "same" else 0))
    urls[keys[mi]["img_url"]] = None
    for j in mc:
        urls[keys[j]["img_url"]] = None
print("pairs", len(pairs), "urls", len(urls), flush=True)
t0 = time.time()
url_list = list(urls)
with ThreadPoolExecutor(max_workers=12) as ex:
    datas = list(ex.map(fetch, url_list))
feats = {}
imgs, idxs = [], []
for u, data in zip(url_list, datas):
    if not data:
        continue
    try:
        imgs.append(crop_img(data))
        idxs.append(u)
    except Exception:
        continue
    if len(imgs) >= 16:
        arr = enc.encode(imgs)
        for uu, vv in zip(idxs, arr):
            feats[uu] = vv
        imgs, idxs = [], []
if imgs:
    arr = enc.encode(imgs)
    for uu, vv in zip(idxs, arr):
        feats[uu] = vv
print("crop feats", len(feats), "/", len(url_list), "%.0fs" % (time.time() - t0), flush=True)

Y, FULL, CROP, TEX = [], [], [], []
for mi, mc, yy in pairs:
    fm = feats.get(keys[mi]["img_url"])
    bf, bc, bt = -1.0, -1.0, 0.0
    for j in mc:
        clip = float(V[mi] @ V[j])
        sj = clip
        if np.abs(C[mi]).sum() > 0 and np.abs(C[j]).sum() > 0:
            sj = 0.9 * clip + 0.1 * float(C[mi] @ C[j])
        bf = max(bf, sj)
        ts = float(np.minimum(T[mi], T[j]).sum())
        if ts > bt:
            bt = ts
        fj = feats.get(keys[j]["img_url"])
        if fm is not None and fj is not None:
            bc = max(bc, float(fm @ fj))
    if bc < -0.5:
        bc = bf
    Y.append(yy); FULL.append(bf); CROP.append(bc); TEX.append(bt)
Y, FULL, CROP, TEX = map(np.array, (Y, FULL, CROP, TEX))
print("单路: full %.4f | crop %.4f | tex %.4f" % (roc_auc_score(Y, FULL), roc_auc_score(Y, CROP), roc_auc_score(Y, TEX)))
best = []
for wf in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
    for wc in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        wt = round(1.0 - wf - wc, 2)
        if wt < 0 or wt > 0.4:
            continue
        sc = wf * FULL + wc * CROP + wt * TEX
        best.append((roc_auc_score(Y, sc), wf, wc, wt))
best.sort(reverse=True)
print("top 10 组合 (AUC | full | crop | tex):")
for a, wf, wc, wt in best[:10]:
    print("  %.4f | %.1f | %.1f | %.1f" % (a, wf, wc, wt))
