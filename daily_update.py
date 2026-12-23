# -*- coding: utf-8 -*-
"""每日增量更新：新图进索引 → 聚水潭多图重编 → 重扫机会点。

上游聚水潭每天 05:00 开始同步（07:30 左右完成），建议每天 08:30 跑本脚本：
    1) 增量编码：索引里没有的新款（各来源）用微调模型编码，追加到当前索引
       - 含 item_json 回退主图：SKU 的 item_json.pic / 商品的 skus[].pic
         （pic 为空的款用回退图，source_key 仍是原始 i_id）
    2) 聚水潭多图：build_jst_multi.py --ckpt ... --force（修了款号前缀匹配）
       - 含 item_json 回退图并入多图索引，供跨颜色/跨角度最高分召回
    3) 重扫机会点：POST /api/opportunities/scan（服务需在跑）

回退图采集逻辑在 jst_fallback_collect.py；不碰主索引 JST 的 source_key 语义。

用法：
    python daily_update.py                # 正常每天跑
    python daily_update.py --limit 50     # 只编前 50 张试跑
    python daily_update.py --skip-jst --skip-scan
"""
from __future__ import annotations

import argparse
import os
import json
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

import build_index as bi  # noqa: E402
import build_texture as bt  # noqa: E402

def _default_ckpt() -> str:
    """用「当前活跃索引」meta 里记的 source_ckpt（v3 索引 → finetuned_gpu_best_v3.pt）。
    2026-12-17 修：之前写死 finetuned_gpu_best.pt，切到 v3 后增量会用旧权重编新图，空间不一致。"""
    try:
        d = active_index_dir()
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        sc = str(meta.get("source_ckpt") or "").strip()
        if sc:
            q = Path(sc)
            if not q.is_absolute():
                q = BASE / q
            if q.exists():
                return str(q)
    except Exception:
        pass
    if active_index_dir().name.lower().endswith("_v4"):
        return str(BASE / "finetuned_gpu_best_v4.pt")
    for n in ("finetuned_gpu_best_v3.pt", "finetuned_gpu_best.pt"):
        if (BASE / n).exists():
            return str(BASE / n)
    return str(BASE / "finetuned_gpu_best_v3.pt")



DEFAULT_SOURCES = "jst,comp,rank,search,ods"
API = "http://127.0.0.1:8848"


def color_feat(url: str):
    """与 build_color_v3.py 同一套 HSV 18 维特征（聚水潭 0.9 结构 + 0.1 颜色要用）。"""
    try:
        import cv2
        from urllib.parse import quote
        if not url:
            return None
        u = url.strip()
        if u.startswith("//"):
            u = "https:" + u
        req = urllib.request.Request(quote(u, safe=":/?&=%#+@!$'()*,;~"),
                                     headers={"User-Agent": "Mozilla/5.0", "Referer": "https://www.taobao.com/"})
        with urllib.request.urlopen(req, timeout=15) as r:
            data = r.read()
        im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            return None
        h, w = im.shape[:2]
        im = im[int(h * 0.1):max(int(h * 0.9), int(h * 0.1) + 1), int(w * 0.1):max(int(w * 0.9), int(w * 0.1) + 1)]
        im = cv2.resize(im, (96, 96))
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype("float32")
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
    except Exception:
        return None


def active_index_dir() -> Path:
    name = os.environ.get("WB_INDEX", "").strip() or (BASE / "active_index.txt").read_text(encoding="utf-8").strip()
    if not name:
        raise SystemExit("active_index.txt 为空")
    return BASE / name


def load_ft_encoder(ckpt: str, threads: int = 8):
    from build_index_dinov3 import DinoV3Encoder
    enc = DinoV3Encoder("cpu", threads)
    if ckpt and Path(ckpt).exists():
        import torch
        ck = torch.load(ckpt, map_location="cpu")
        st = ck.get("state", ck) if isinstance(ck, dict) else ck
        # 云端训练用的是 transformers 4.56（layer.X.*），本地 5.x 是 model.layer.X.*
        if st and not any(k.startswith("model.layer.") for k in list(st)[:50]):
            st = {(("model." + k) if k.startswith("layer.") else k): v for k, v in st.items()}
        miss = enc.model.load_state_dict(st, strict=False)
        print(f"  权重已载入 {Path(ckpt).name} (missing={len(miss[0])}, unexpected={len(miss[1])})", flush=True)
    return enc


def step_index(ckpt: str, sources: list[str], limit: int) -> int:
    d = active_index_dir()
    keys = json.loads((d / "keys.json").read_text(encoding="utf-8"))
    vecs = np.load(d / "vectors.npy").astype("float32")
    tex = np.load(d / "texture.npy") if (d / "texture.npy").exists() else None
    color_path = d / "color.npy"
    color = None
    if color_path.exists():
        try:
            _c = np.load(color_path).astype("float32")
            if _c.shape[0] == len(keys):
                color = _c
        except Exception:
            color = None
    have = {bi.key_of(k): i for i, k in enumerate(keys)}
    if len(vecs) != len(keys) or (tex is not None and len(tex) != len(keys)):
        raise ValueError("索引行数不一致，已停止更新")
    print(f"[1/3] 当前索引 {len(keys)} 条（{d.name}）", flush=True)

    items = bi.collect_sources(sources, 0)
    pending = [it for it in items if bi.key_of(it) not in have or (
        it["source_type"] == "jst" and it["img_url"] != keys[have[bi.key_of(it)]].get("img_url"))]
    if limit:
        pending = pending[:limit]
    print(f"      采集 {len(items)} 条，新增或换图待编码 {len(pending)} 条", flush=True)
    if not pending:
        return 0

    enc = load_ft_encoder(ckpt)
    t0 = time.time()
    add_v, add_k, add_t, add_c = [], [], [], []
    buf_imgs, buf_meta = [], []
    BATCH = 8

    def flush():
        nonlocal buf_imgs, buf_meta
        if not buf_imgs:
            return
        arr = enc.encode(buf_imgs)
        add_v.append(arr)
        for m in buf_meta:
            add_k.append(m)
            h = None
            try:
                if tex is not None and m.get("source_type") in ("rank", "search", "comp", "jst"):
                    h = bt.one(m)
            except Exception:
                h = None
            add_t.append(h if h is not None else np.zeros(bt.LBP_BINS, dtype="float32"))
            if color is not None:
                c = color_feat(m.get("img_url") or "")
                add_c.append(c if c is not None else np.zeros(18, dtype="float32"))
        buf_imgs, buf_meta = [], []

    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(bi.fetch_and_gate, it): it for it in pending}
        for fut in as_completed(futs):
            it = futs[fut]
            data, dig, size, why = fut.result()
            if data is None:
                continue
            try:
                im = bi.prepare_image(data).resize((224, 224))
            except Exception:
                continue
            buf_imgs.append(im)
            buf_meta.append({**it, "image_hash": dig, "w": size[0], "h": size[1]})
            if len(buf_imgs) >= BATCH:
                flush()
    flush()
    if not add_v:
        print("      没有成功编码的新图", flush=True)
        return 0

    new_v = np.vstack(add_v).astype("float32")
    new_rows = []
    for m in add_k:
        new_rows.append({
            "source_type": m.get("source_type"), "source_key": m.get("source_key"),
            "image_hash": m.get("image_hash"), "img_url": m.get("img_url"), "shop_name": m.get("shop_name"),
            "style_code": m.get("style_code"), "item_id": m.get("item_id"),
            "item_name": m.get("item_name"), "category": m.get("category"),
            **({"fallback_source": m["fallback_source"]} if m.get("fallback_source") else {}),
        })

    # Refresh successful replacements in place. Failed downloads leave existing vectors intact.
    append = []
    keys2 = list(keys)
    for i, row in enumerate(new_rows):
        old = have.get(bi.key_of(row))
        if old is None:
            append.append(i)
            keys2.append(row)
        else:
            keys2[old] = {**keys[old], **row}
            if "fallback_source" not in row:
                keys2[old].pop("fallback_source", None)
            vecs[old] = new_v[i]
            if tex is not None:
                tex[old] = add_t[i]
            if color is not None:
                color[old] = add_c[i]
    vecs2 = np.vstack([vecs, new_v[append]])
    np.save(d / "vectors.npy", vecs2)
    (d / "keys.json").write_text(json.dumps(keys2, ensure_ascii=False), encoding="utf-8")
    if tex is not None:
        tex2 = np.vstack([tex, np.array(add_t, dtype="float32")[append]])
        np.save(d / "texture.npy", tex2)
    if color is not None and len(add_c) == len(new_rows):
        color2 = np.vstack([color, np.array(add_c, dtype="float32")[append]])
        np.save(color_path, color2)
        try:
            cm = json.loads((d / "color.meta.json").read_text(encoding="utf-8")) if (d / "color.meta.json").exists() else {}
            cm.update({"count": int(color2.shape[0]), "dim": 18,
                       "nonzero": int((np.abs(color2).sum(axis=1) > 0).sum()),
                       "built_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
            (d / "color.meta.json").write_text(json.dumps(cm, ensure_ascii=False, indent=1), encoding="utf-8")
        except Exception:
            pass
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    meta["count"] = int(vecs2.shape[0])
    meta["built_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    meta["last_incremental"] = {"added": len(append), "refreshed": len(new_rows)-len(append), "at": meta["built_at"]}
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"      新增 {len(append)} 条，换图 {len(new_rows)-len(append)} 条 → {d.name} 共 {vecs2.shape[0]} 条（{time.time()-t0:.0f}s）", flush=True)
    return int(len(new_rows))


def step_jst_multi(ckpt: str) -> None:
    d = active_index_dir()
    out = d / "jst_multi.npz"
    cmd = [sys.executable, str(BASE / "build_jst_multi.py"),
           "--ckpt", ckpt, "--force", "--out", str(out)]
    print("[2/3] 重编聚水潭多图：", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=str(BASE), capture_output=True, text=True, timeout=3600)
    stdout = r.stdout or ""
    lines = [l.strip() for l in stdout.splitlines() if l.strip()]
    # 把回退图采集结果单独提到前面，别被后面的编码进度刷掉（调度状态会抓末行）
    fb = " | ".join(l for l in lines if "回退图" in l or "回退主图" in l)
    tail = " | ".join(lines[-3:])
    print("      " + ((fb + " | ") if fb else "") + (tail or (r.stderr or "")[-300:]), flush=True)


def step_scan() -> None:
    print("[3/3] 重扫机会点", flush=True)
    req = urllib.request.Request(API + "/api/opportunities/scan", data=b"{}",
                                 headers={"Content-Type": "application/json"})
    try:
        d = json.loads(urllib.request.urlopen(req, timeout=1800).read().decode("utf-8"))
        print("      stats:", json.dumps(d.get("stats"), ensure_ascii=False), flush=True)
    except Exception as e:
        print("      扫描失败（服务没起？）:", e, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=_default_ckpt())
    ap.add_argument("--sources", default=DEFAULT_SOURCES)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-index", action="store_true")
    ap.add_argument("--skip-jst", action="store_true")
    ap.add_argument("--skip-scan", action="store_true")
    args = ap.parse_args()
    if (not args.skip_index or not args.skip_jst) and not Path(args.ckpt).is_file():
        raise SystemExit("找不到索引所需微调权重，已停止写入：" + args.ckpt)
    t0 = time.time()
    print(f"=== 每日增量 {datetime.now():%Y-%m-%d %H:%M:%S} ===", flush=True)
    if not args.skip_index:
        step_index(args.ckpt, [s.strip() for s in args.sources.split(",") if s.strip()], args.limit)
    if not args.skip_jst:
        step_jst_multi(args.ckpt)
    if not args.skip_scan:
        step_scan()
    print(f"=== 完成 {time.time()-t0:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
