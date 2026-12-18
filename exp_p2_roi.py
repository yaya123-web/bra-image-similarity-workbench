# -*- coding: utf-8 -*-
"""P2 前置实验：主体分割 → 商品区域 patch → ROI 特征 / 局部匹配，对撞 v4 整图分。

只读实验，不改线上索引与阈值。
样本：selection_calib_pairs 全部人工判定（same / diff，similar 训练口径算 diff）。
每张图：
    segformer-b0-human-parsing 分割 → 掩码 A=衣物类（上衣/裙/裤/连衣裙/帽/腰带/包/围巾）
                                      掩码 B=躯干区（去掉背景/头发/脸/手臂/腿/鞋）
    无人像（平铺图）→ SAM2 中心点提示取主体；仍失败 → 全图
    DINOv3 ViT-L + v4 微调权重 → 196 个 patch token（14×14）
每一对：
    g      整图分（线上口径，取自 v4 索引向量）
    mB/mA  掩码内 patch 均值的余弦
    pB/pA  掩码内 patch 双向最近邻 top-k 均值
    rB     掩码内双向最近邻互选率
    LR(g, m, p) 5 折 OOF 融合
指标：AUC；以及「与线上同误判率下的召回」。
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np
import pymysql
import yaml
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
IDX = BASE / "image_index_dinov3_ft_v4"
CACHE = BASE / "p2_cache"
WORK = BASE / os.environ.get("P2_WORK", "p2_work")   # P2_WORK=p2_work_base + P2_BASE=1 → 原始 DINOv3（未微调）的 patch
for d in (CACHE, WORK):
    d.mkdir(exist_ok=True)
MODEL_PRE = r"C:/Users/HZ/.cache/modelscope/models/facebook--dinov3-vitl16-pretrain-lvd1689m/snapshots/master"
CKPT = str(BASE / "finetuned_gpu_best_v4.pt")
SEGF = next((Path(os.path.expanduser("~/.cache/huggingface/hub")) / "models--matei-dorian--segformer-b0-finetuned-human-parsing" / "snapshots").glob("*"))
N_REG = 4
GRID = 14
THR = {"own": 0.77, "jst": 0.68}

import torch
torch.set_num_threads(6)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fetch(url: str) -> bytes | None:
    url = (url or "").strip()
    if not url:
        return None
    if url.startswith("//"):
        url = "https:" + url
    hd = {"User-Agent": "Mozilla/5.0"}
    if "img.alicdn.com" in url or "taobao" in url:
        hd["Referer"] = "https://www.taobao.com/"
    try:
        req = Request(quote(url, safe=":/?&=%#+@!$'()*,;~"), headers=hd)
        with urlopen(req, timeout=15) as r:
            return r.read()
    except Exception:
        return None


def load_pairs_and_images():
    keys = json.loads((IDX / "keys.json").read_text(encoding="utf-8"))
    jbs = {}
    for k in keys:
        if k.get("source_type") == "jst":
            jbs.setdefault(str(k.get("style_code")), []).append(k["img_url"])
    cfg = yaml.safe_load(open(BASE / "config.yaml", encoding="utf-8"))["mysql"]
    c = pymysql.connect(host=cfg["host"], port=int(cfg.get("port", 3306)), user=cfg["user"], password=cfg["password"],
                        charset="utf8mb4", cursorclass=pymysql.cursors.DictCursor)
    with c.cursor() as cur:
        cur.execute("""SELECT pair_key, verdict, market_img_url, own_img_url FROM yingd.selection_calib_pairs
                       WHERE verdict IN ('same','diff','similar') ORDER BY id""")
        rows = cur.fetchall()
    c.close()
    pairs, imgs = [], {}
    for r in rows:
        a, b = r["pair_key"].split("|", 1)
        if b.startswith("jst:"):
            pics = list(dict.fromkeys([u for u in jbs.get(b.split(":", 1)[1], []) if u]))
            dom = "jst"
        else:
            pics = [r["own_img_url"]] if r["own_img_url"] else []
            dom = "own"
        if not r["market_img_url"] or not pics:
            continue
        ia = imgs.setdefault(r["market_img_url"], len(imgs))
        ib = [imgs.setdefault(u, len(imgs)) for u in pics]
        pairs.append({"key": r["pair_key"], "dom": dom, "y": 1 if r["verdict"] == "same" else 0,
                      "a": ia, "b": ib})
    return pairs, list(imgs.keys())


def get_img(url: str) -> Image.Image | None:
    p = CACHE / (hashlib.sha1(url.encode("utf-8")).hexdigest() + ".img")
    if not p.exists():
        data = fetch(url)
        if data is None:
            return None
        p.write_bytes(data)
    try:
        return Image.open(p).convert("RGB")
    except Exception:
        return None


class Masker:
    GARM = {1, 4, 5, 6, 7, 8, 16, 17}
    DROP = {0, 2, 9, 10, 11, 12, 13, 14, 15}

    def __init__(self):
        from transformers import SegformerForSemanticSegmentation
        self.torch = torch
        self.model = SegformerForSemanticSegmentation.from_pretrained(str(SEGF)).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self._sam = None
        self.n_sam = 0

    def _cells(self, m: np.ndarray) -> np.ndarray:
        return m.reshape(GRID, 16, GRID, 16).mean(axis=(1, 3))

    def __call__(self, sq: Image.Image) -> tuple[np.ndarray, np.ndarray, int]:
        """sq: 224×224 的 DINO 输入图。返回 (cellsA, cellsB, kind)，kind 0 平铺兜底 1 人体解析 2 SAM2。"""
        x = torch.from_numpy(np.asarray(sq.resize((512, 512)), dtype=np.uint8).copy()).permute(2, 0, 1)[None].float() / 255
        with torch.no_grad():
            lab = self.model(pixel_values=(x - self.mean) / self.std).logits.argmax(1)[0].numpy().astype(np.uint8)
        lab = np.asarray(Image.fromarray(lab).resize((224, 224), Image.NEAREST))
        mA, mB = np.isin(lab, list(self.GARM)), ~np.isin(lab, list(self.DROP))
        if mB.mean() < 0.03:
            m = self._sam_mask(sq)
            if m is not None and m.mean() > 0.03:
                return self._cells(m), self._cells(m), 2
            ones = np.ones((GRID, GRID), np.float32)
            return ones, ones, 0
        return self._cells(mA), self._cells(mB), 1

    def _sam_mask(self, sq: Image.Image):
        if self._sam is None:
            from transformers import Sam2Model, Sam2Processor
            mp = r"C:/Users/HZ/.cache/modelscope/models/facebook--sam2.1-hiera-tiny/snapshots/master"
            self._sam = (Sam2Processor.from_pretrained(mp), Sam2Model.from_pretrained(mp).eval())
        self.n_sam += 1
        proc, model = self._sam
        im = sq.resize((512, 512))
        pts = [[[256, 256], [180, 230], [332, 230], [256, 340], [256, 150]]]
        inputs = proc(images=im, input_points=[pts], input_labels=[[[1] * 5]], return_tensors="pt")
        with torch.no_grad():
            out = model(**inputs, multimask_output=True)
        iou = out.iou_scores.reshape(-1)
        k = int(iou.argmax())
        m = out.pred_masks[0].reshape(-1, *out.pred_masks.shape[-2:])[k].numpy() > 0
        return np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((224, 224), Image.NEAREST)) > 127


def stage_a(urls):
    n = len(urls)
    tk_path = WORK / "tokens.f16"
    tok = np.memmap(tk_path, dtype=np.float16, mode="w+" if not tk_path.exists() else "r+", shape=(n, 196, 1024))
    gpath, mpath, dpath = WORK / "g.npy", WORK / "masks.npz", WORK / "done.npy"
    G = np.load(gpath) if gpath.exists() else np.zeros((n, 1024), np.float32)
    if mpath.exists():
        z = np.load(mpath)
        CA, CB, KIND = z["A"], z["B"], z["K"]
    else:
        CA = np.ones((n, GRID, GRID), np.float32); CB = np.ones((n, GRID, GRID), np.float32); KIND = np.zeros(n, np.uint8)
    done = np.load(dpath) if dpath.exists() else np.zeros(n, bool)
    bpath = WORK / "bad.npy"
    bad = np.load(bpath) if bpath.exists() else np.zeros(n, bool)
    todo = [i for i in range(n) if not done[i]]
    log(f"图片 {n} 张，待处理 {len(todo)}")
    if not todo:
        return tok, G, CA, CB, KIND, done & ~bad

    from transformers import AutoModel
    model = AutoModel.from_pretrained(MODEL_PRE).eval()
    ck = torch.load(CKPT, map_location="cpu")
    if os.environ.get("P2_BASE") == "1":
        log("使用原始 DINOv3（未微调）")
    else:
        state = ck.get("state", ck) if isinstance(ck, dict) else ck
        mi = model.load_state_dict(state, strict=False)
        log(f"v4 权重载入 missing={len(mi.missing_keys)} unexpected={len(mi.unexpected_keys)}")
        del state; gc.collect()
    del ck; gc.collect()
    for p in model.parameters():
        p.requires_grad = False
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    masker = Masker()

    def save():
        tok.flush(); np.save(gpath, G); np.savez(mpath, A=CA, B=CB, K=KIND); np.save(dpath, done); np.save(bpath, bad)

    t0 = time.time()
    it = iter(todo)

    def pull(i):
        im = get_img(urls[i])
        if im is None:
            return None
        sq = im.resize((224, 224))
        if os.environ.get("P2_GRAY") == "1":   # 去色通道：灰度复制成三通道
            sq = Image.merge("RGB", [sq.convert("L")] * 3)
        return (i, sq)

    with ThreadPoolExecutor(6) as ex:
        win = []
        while True:
            while len(win) < 12:
                i = next(it, None)
                if i is None:
                    break
                win.append(ex.submit(pull, i))
            if not win:
                break
            f = win.pop(0)
            try:
                r = f.result()
            except Exception:
                r = None
            if r is None:
                done[i] = True
                bad[i] = True
                continue
            i, sq = r
            try:
                x = torch.from_numpy(np.asarray(sq, dtype=np.uint8).copy()).permute(2, 0, 1)[None].float() / 255
                with torch.no_grad():
                    h = model(pixel_values=(x - mean) / std).last_hidden_state
                p = h[0, 1 + N_REG:, :]
                f_g = h[0, 0, :] + p.mean(dim=0)
                G[i] = (f_g / f_g.norm()).numpy().astype(np.float32)
                tok[i] = (p / p.norm(dim=-1, keepdim=True)).numpy().astype(np.float16)
                CA[i], CB[i], KIND[i] = masker(sq)
            except Exception as e:
                log("fail", i, repr(e)[:80])
            done[i] = True
            if done.sum() % 200 == 0:
                el = time.time() - t0
                log(f"{int(done.sum())}/{n}  {el:.0f}s  sam兜底 {masker.n_sam}")
                save()
    save()
    log(f"阶段A完成 {int((done & ~bad).sum())}/{n}（缺图 {int(bad.sum())}）  用时 {(time.time()-t0)/60:.1f} 分钟")
    return tok, G, CA, CB, KIND, done & ~bad


def pair_feats(ia, ib, tok, G, CA, CB):
    g = float(G[ia] @ G[ib])
    ta, tb = tok[ia].astype(np.float32), tok[ib].astype(np.float32)
    out = {"g": g, "graw": g}
    for nm, C in (("A", CA), ("B", CB)):
        ca, cb = C[ia] >= 0.4, C[ib] >= 0.4
        if ca.sum() < 2 or cb.sum() < 2:
            ca, cb = np.ones((GRID, GRID), bool), np.ones((GRID, GRID), bool)
        va, vb = ta[ca.ravel()], tb[cb.ravel()]
        out["m" + nm] = float(va.mean(0) @ vb.mean(0) / (np.linalg.norm(va.mean(0)) * np.linalg.norm(vb.mean(0))))
        s = va @ vb.T
        ab, ba = s.max(1), s.max(0)
        k = int(max(3, round(0.15 * min(len(ab), len(ba)))))
        out["p" + nm] = float((np.sort(ab)[-k:].mean() + np.sort(ba)[-k:].mean()) / 2)
        if nm == "B":
            out["rB"] = float((s.argmax(0)[s.argmax(1)] == np.arange(len(ab))).mean())
            out["na"], out["nb"] = int(ca.sum()), int(cb.sum())
    return out


def oof(dom, rows, feats, base):
    y = np.array([r["y"] for r in rows])
    g = np.array([f["g"] for f in feats])
    thr = THR[dom]

    def rec_fpr(sc, t):
        return 100 * (sc[y == 1] >= t).mean(), 100 * (sc[y == 0] >= t).mean()

    log(f"\n==== {dom.upper()}  same {int(y.sum())} / diff {int((1-y).sum())} ====")
    r0, f0 = rec_fpr(g, thr)
    log(f"整图 g        AUC {roc_auc_score(y, g):.4f}  线上阈值 {thr}: 召回 {r0:.1f}% 误判 {f0:.1f}%")
    for k in ("mA", "mB", "pA", "pB", "rB"):
        sc = np.array([f[k] for f in feats])
        log(f"  {k:10s} AUC {roc_auc_score(y, sc):.4f}")
    for nm, cols in (("g+mB+pB", ("g", "mB", "pB")), ("g+mA+pA", ("g", "mA", "pA")), ("g+pB", ("g", "pB")), ("g+rB", ("g", "rB"))):
        X = np.array([[f[c] for c in cols] for f in feats], dtype=np.float64)
        oofp = np.zeros(len(y)); tp = fp = 0
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
            sc = StandardScaler().fit(X[tr])
            lr = LogisticRegression(max_iter=2000).fit(sc.transform(X[tr]), y[tr])
            ptr, pte = lr.predict_proba(sc.transform(X[tr]))[:, 1], lr.predict_proba(sc.transform(X[te]))[:, 1]
            oofp[te] = pte
            tgt = (g[tr][y[tr] == 0] >= thr).mean()
            t = np.quantile(ptr[y[tr] == 0], 1 - tgt)
            tp += int((pte[y[te] == 1] >= t).sum()); fp += int((pte[y[te] == 0] >= t).sum())
        log(f"  LR {nm:8s} AUC {roc_auc_score(y, oofp):.4f}  同误判率下召回 {100*tp/y.sum():.1f}%（误判 {100*fp/(1-y).sum():.1f}%）  系数 {np.round(lr.coef_[0]/sc.scale_, 2).tolist()}")
    kind = np.array([f["kind"] for f in feats])
    for k, lab_ in ((0, "无人体/平铺"), (1, "人体解析")):
        m = kind == k
        if m.sum() > 20:
            log(f"  [{lab_}] {int(m.sum())} 对  g AUC {roc_auc_score(y[m], g[m]):.4f}  mB {roc_auc_score(y[m], np.array([f['mB'] for f in feats])[m]):.4f}  pB {roc_auc_score(y[m], np.array([f['pB'] for f in feats])[m]):.4f}")


def main():
    pairs, urls = load_pairs_and_images()
    tok, G, CA, CB, KIND, done = stage_a(urls)
    # 对账：重算整图向量与线上索引向量是否一致
    global COL, urlrow, urls_
    keys = json.loads((IDX / "keys.json").read_text(encoding="utf-8"))
    V = np.load(IDX / "vectors.npy")
    COL = np.load(IDX / "color.npy") if (IDX / "color.npy").exists() else None
    urlrow = {}
    for i, k in enumerate(keys):
        if k.get("img_url"):
            urlrow.setdefault(k["img_url"], i)
    urls_ = urls
    pos = {}
    for i, k in enumerate(keys):
        pos.setdefault((k.get("source_type"), str(k.get("source_key"))), i)
    chk = []
    for p in pairs[:200]:
        st, sk = p["key"].split("|")[0].split(":", 1)
        j = pos.get((st, sk))
        if j is not None and done[p["a"]]:
            chk.append(float(G[p["a"]] @ V[j]))
    if chk:
        log(f"对账：重算整图 vs 线上索引 余弦 最小 {min(chk):.4f} 均值 {np.mean(chk):.4f}（应≈1）")
    rows = {"own": [], "jst": []}
    feats = {"own": [], "jst": []}
    miss = 0
    for p in pairs:
        if not done[p["a"]] or not any(done[b] for b in p["b"]):
            miss += 1
            continue
        fs = [pair_feats(p["a"], b, tok, G, CA, CB) for b in p["b"] if done[b]]
        if p["dom"] == "jst" and COL is not None:
            ra, rb = urlrow.get(urls[p["a"]]), [urlrow.get(urls[b]) for b in p["b"] if done[b]]
            if ra is not None and all(r is not None for r in rb):
                for f, r in zip(fs, rb):
                    if np.abs(COL[ra]).sum() > 0 and np.abs(COL[r]).sum() > 0:
                        f["g"] = 0.9 * f["g"] + 0.1 * float(COL[ra] @ COL[r])
        agg = {k: max(f[k] for f in fs) for k in fs[0] if k not in ("kind",)}
        agg["kind"] = int(KIND[p["a"]] != 0 or any(KIND[b] != 0 for b in p["b"]))
        agg["verdict"] = p["y"]
        agg["pair_key"] = p["key"]
        rows[p["dom"]].append(p); feats[p["dom"]].append(agg)
    log(f"可评对象 own {len(rows['own'])} / jst {len(rows['jst'])}，缺图 {miss}")
    import csv
    with open(WORK / "p2_pairs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(feats["own"][0].keys()))
        w.writeheader()
        for d in feats.values():
            w.writerows(d)
    np.savez(WORK / "kind.npz", K=KIND)
    log(f"掩码类型统计：平铺兜底 {int((KIND==0).sum())} / 人体解析 {int((KIND==1).sum())} / SAM2 {int((KIND==2).sum())}")
    for d in ("own", "jst"):
        oof(d, rows[d], feats[d], None)


if __name__ == "__main__":
    main()
