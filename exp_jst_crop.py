# -*- coding: utf-8 -*-
"""中心裁切（去边缘 20%）对聚水潭匹配是否有效：在 555 对标注上对比 整图 vs 裁切 vs 融合。

用法：python exp_jst_crop.py
"""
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


def load_enc():
    enc = DinoV3Encoder("cpu", 8)
    import torch
    ck = torch.load(CKPT, map_location="cpu")
    st = ck.get("state", ck) if isinstance(ck, dict) else ck
    if st and not any(k.startswith("model.layer.") for k in list(st)[:50]):
        st = {(("model." + k) if k.startswith("layer.") else k): v for k, v in st.items()}
    miss = enc.model.load_state_dict(st, strict=False)
    print("ckpt loaded missing", len(miss[0]), "unexpected", len(miss[1]), flush=True)
    return enc


# --- calib jst pairs ---
my = S.CFG["mysql"]
conn = pymysql.connect(host=my["host"], port=int(my.get("port", 3306)), user=my["user"],
                       password=my["password"], charset="utf8mb4",
                       cursorclass=pymysql.cursors.DictCursor)
with conn.cursor() as cur:
    cur.execute("""SELECT pair_key, verdict FROM yingd.selection_calib_pairs
                   WHERE verdict IN ('same','diff') AND pair_key LIKE '%|jst:%'""")
    rows = cur.fetchall()
conn.close()

pairs = []
urls = {}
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

# 额外难例：竞店体育课 vs 聚水潭 AS22E224
hard_m = pos.get(("rank", "0000Af0tP1uDYy8sgytL3NCsIjZ5ERtgecQJuWB6wWfojik"))
hard_j = [i for i, k in enumerate(keys) if k.get("source_type") == "jst" and "AS22E224" in str(k.get("style_code"))]
for i in ([hard_m] if hard_m is not None else []) + hard_j:
    urls[keys[i]["img_url"]] = None

print("pairs", len(pairs), "unique urls", len(urls), flush=True)
t0 = time.time()
url_list = list(urls)
with ThreadPoolExecutor(max_workers=12) as ex:
    data_list = list(ex.map(fetch, url_list))
print("download done %.0fs" % (time.time() - t0), flush=True)

enc = load_enc()
feats = {}
imgs, idxs = [], []
for idx, (u, data) in enumerate(zip(url_list, data_list)):
    if not data:
        continue
    try:
        imgs.append(crop_img(data))
        idxs.append(u)
    except Exception:
        continue
    if len(imgs) >= 16:
        arr = enc.encode(imgs)
        for u, v in zip(idxs, arr):
            feats[u] = v
        imgs, idxs = [], []
if imgs:
    arr = enc.encode(imgs)
    for u, v in zip(idxs, arr):
        feats[u] = v
print("crop feats", len(feats), "/", len(url_list), "%.0fs" % (time.time() - t0), flush=True)

y, full, crop = [], [], []
for mi, mc, yy in pairs:
    fm = feats.get(keys[mi]["img_url"])
    bf, bc = -1.0, -1.0
    for j in mc:
        bf = max(bf, float(V[mi] @ V[j]))
        fj = feats.get(keys[j]["img_url"])
        if fm is not None and fj is not None:
            bc = max(bc, float(fm @ fj))
    if bc < -0.5:
        bc = bf
    y.append(yy)
    full.append(bf)
    crop.append(bc)
y, full, crop = np.array(y), np.array(full), np.array(crop)
print("AUC full %.4f | crop %.4f | n=%d same=%d" % (roc_auc_score(y, full), roc_auc_score(y, crop), len(y), y.sum()))
for w in (0.2, 0.3, 0.4, 0.5):
    print("  blend full %.1f + crop %.1f -> AUC %.4f" % (1 - w, w, roc_auc_score(y, (1 - w) * full + w * crop)))
print("  max(full,crop) -> AUC %.4f" % roc_auc_score(y, np.maximum(full, crop)))

# 难例
if hard_m is not None and hard_j:
    fm_e = feats.get(keys[hard_m]["img_url"])
    print("=== 难例：体育课竞店 vs 聚水潭 AS22E224 ===")
    for j in hard_j:
        fj_e = feats.get(keys[j]["img_url"])
        print("  %s | full %.4f | crop %.4f" % (
            str(keys[j].get("style_code"))[:24],
            float(V[hard_m] @ V[j]),
            float(fm_e @ fj_e) if fm_e is not None and fj_e is not None else -1))
