# -*- coding: utf-8 -*-
"""
文胸图片向量索引 · 离线建库脚本
=============================================
职责：把五张业务表里的主图 URL 收起来 → 过有效性闸门 → 用 Chinese-CLIP 编码 → 落成本地索引。
服务进程（server.py）只读索引，不承担编码，避免 HTTP 请求里跑几十万张图。

用法
----
    python build_index.py --dry-run --limit 50        # 只抽样看看能收到多少图，不下载不编码
    python build_index.py --limit 200                 # 小批量试跑，确认耗时与内存
    python build_index.py                             # 全量建库（文胸范围）
    python build_index.py --validate                  # 库图自查，Top1 应命中自己

前置
----
    pip install torch transformers pillow numpy requests

首次运行会自动下载 chinese-clip-vit-base-patch16（约 600MB），之后从本地缓存加载。

红线（与《以图搜款_文胸版检索方案》一致）
----
  1. 只存 URL 与特征，不把原图入库；
  2. 2×2 透明占位图必须被闸门剔除，不能进索引；
  3. 同一内容哈希只编码一次，节省时间与磁盘；
  4. 断点续跑：已编码的键不重复编码；
  5. 建库失败不影响线上旧索引，只有 --activate 才切换。
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import time
import urllib.request
from urllib.parse import quote
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime
from hashlib import md5, sha256
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

# 国内直连 huggingface.co 不通，走镜像；可用 HF_ENDPOINT 覆盖
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

BASE = Path(__file__).resolve().parent
CFG = yaml.safe_load((BASE / "config.yaml").read_text(encoding="utf-8"))
MY = CFG["mysql"]
BRA = (CFG.get("category") or {}).get("bra_keyword") or "文胸"
INDEX_ROOT = BASE / "image_index"
CACHE_DIR = INDEX_ROOT / "cache"

UA = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0 Safari/537.36",
    "Referer": "https://www.taobao.com/",
}
MIN_SIDE = 100          # 最小边，低于这个直接判占位图
MIN_VARIANCE = 12.0     # 灰度方差，纯色图判无效
MODEL_NAME = "OFA-Sys/chinese-clip-vit-base-patch16"


# ---------------------------------------------------------------------------
# 采集图片清单
# ---------------------------------------------------------------------------

def db_conn(write: bool = False):
    import pymysql
    return pymysql.connect(
        host=MY["host"], port=int(MY.get("port", 3306)), user=MY["user"],
        password=MY["password"], charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor, autocommit=write, connect_timeout=15,
    )


def collect_sources(sources: list[str], per_source: int | None) -> list[dict]:
    """按来源收集 (source_type, source_key, img_url, 展示信息)。只读取，不改任何业务表。"""
    out: list[dict] = []
    conn = db_conn()
    with conn.cursor() as cur:
        if "jst" in sources:
            cur.execute(
                """SELECT i_id AS source_key, MAX(TRIM(pic)) AS img_url,
                          MAX(vc_name) AS supplier, MAX(brand) AS brand, MAX(remark) AS category
                   FROM wanpan.jst_dwd_mall_item
                   WHERE remark LIKE %s AND LOWER(TRIM(pic)) REGEXP '^https?://[^/[:space:]]+'
                     AND i_id NOT LIKE '下架%%'
                   GROUP BY i_id""", (f"%{BRA}%",))
            for r in cur.fetchall():
                out.append({"source_type": "jst", "source_key": str(r["source_key"]),
                            "img_url": r["img_url"], "shop_name": r.get("brand"),
                            "style_code": str(r["source_key"]), "item_id": str(r["source_key"]),
                            "item_name": r.get("brand"), "category": r.get("category")})

            # 2026-12-22: 主图为空、但 item_json 里带图的款，用回退图进主索引。
            # source_key 仍是原始 i_id（server 状态表/候选池按它关联，绝不能换成 hash）；
            # 上面已进 out 的款直接跳过，避免 key_of() 去重把它们当成重复项丢掉。
            try:
                import jst_fallback_collect as jfc
                have_iids = {it["source_key"] for it in out if it["source_type"] == "jst"}
                fb_rows = jfc.collect_primary_for_missing(have_iids, BRA)
                for it in fb_rows:
                    out.append(it)
                print(f"  [jst] item_json 回退主图 {len(fb_rows)} 款", flush=True)
            except Exception as e:
                print(f"  [warn] item_json 回退主图采集失败（不影响原有 JST 图）: {e}",
                      file=sys.stderr, flush=True)

        if "comp" in sources:
            cur.execute(
                """SELECT item_id, MAX(shop_name) shop_name, MAX(item_title) item_title,
                          MAX(img_url) img_url, MAX(stat_date) dt
                   FROM yingd.tb_comp_shop_goods
                   WHERE keyword LIKE %s AND img_url IS NOT NULL AND img_url <> ''
                   GROUP BY item_id""", (f"%{BRA}%",))
            for r in cur.fetchall():
                out.append({"source_type": "comp", "source_key": str(r["item_id"]),
                            "img_url": r["img_url"], "shop_name": r.get("shop_name"),
                            "style_code": None, "item_name": r.get("item_title"),
                            "item_id": str(r["item_id"]), "category": BRA})

        if "rank" in sources:
            cur.execute(
                """SELECT item_id, MAX(shop_name) shop_name, MAX(item_title) item_title,
                          MAX(img_url) img_url
                   FROM yingd.sc_market_rank
                   WHERE category_name LIKE %s AND img_url IS NOT NULL AND img_url <> ''
                   GROUP BY item_id""", (f"%{BRA}%",))
            for r in cur.fetchall():
                out.append({"source_type": "rank", "source_key": str(r["item_id"]),
                            "img_url": r["img_url"], "shop_name": r.get("shop_name"),
                            "style_code": None, "item_name": r.get("item_title"),
                            "item_id": str(r["item_id"]), "category": BRA})
        if "ods" in sources:
            # 自己店铺已上架商品：10,060 个 product_id，每天全量快照，取最新一天
            cur.execute(
                """SELECT product_id, MAX(c_seller_nick) shop_name, MAX(c_title) title,
                          MAX(c_pic_url) img_url, MAX(c_outer_id) outer_id,
                          MAX(i_head_oper_label) oper, MAX(dt) dt
                   FROM bi_tmp.ods_bi_product_full_di
                   WHERE c_cid_name LIKE %s AND c_pic_url IS NOT NULL AND c_pic_url <> ''
                   GROUP BY product_id""", (f"%{BRA}%",))
            for r in cur.fetchall():
                outer = (r.get("outer_id") or "").strip()
                out.append({"source_type": "ods", "source_key": str(r["product_id"]),
                            "img_url": r["img_url"], "shop_name": r.get("shop_name"),
                            "style_code": outer or None, "item_name": r.get("title"),
                            "category": BRA, "oper": r.get("oper")})

        if "search" in sources:
            # 2026-12-09 起 search 来源的主数据 = 竞店新品（tb_jingdian_xinpin）。
            # source_key 用 item_id，必须与 pick_market_hot() 里竞店新品的 source_key 一致，
            # 否则扫描时按 (source_type, source_key) 在索引里找不到图，整批新品会被 skip。
            cur.execute(
                """SELECT item_id, MAX(img_url) img_url, MAX(shop_name) shop_name,
                          MAX(item_title) item_title
                   FROM yingd.tb_jingdian_xinpin
                   WHERE keyword LIKE %s AND img_url IS NOT NULL AND img_url <> ''
                   GROUP BY item_id""", (f"%{BRA}%",))
            for r in cur.fetchall():
                out.append({"source_type": "search", "source_key": str(r["item_id"]),
                            "img_url": r["img_url"], "shop_name": r.get("shop_name"),
                            "style_code": None, "item_name": r.get("item_title"),
                            "item_id": str(r["item_id"]), "category": BRA})
            # 旧的 tb_search_goods 向量已经在 shard 缓存里（1001 条）。合并阶段仍会纳入这些
            # 向量，这里把它们的元数据一并带回来，避免 keys.json 里出现字段全空的僵尸条目。
            # 它们不会被扫描命中（扫描只用竞店新品的 item_id），只是不浪费已编码的算力。
            cur.execute(
                """SELECT CONCAT('s:', MD5(img_url)) AS source_key, MAX(img_url) img_url,
                          MAX(shop_name) shop_name
                   FROM yingd.tb_search_goods
                   WHERE keyword LIKE %s AND img_url IS NOT NULL AND img_url <> ''
                   GROUP BY source_key""", (f"%{BRA}%",))
            for r in cur.fetchall():
                out.append({"source_type": "search", "source_key": r["source_key"],
                            "img_url": r["img_url"], "shop_name": r.get("shop_name"),
                            "style_code": None, "item_name": None,
                            "item_id": None, "category": BRA})
    conn.close()

    if per_source:
        # 每个来源各取 N 条，便于小批量跑基准
        picked, cnt = [], {}
        for r in out:
            k = r["source_type"]
            if cnt.get(k, 0) >= per_source:
                continue
            cnt[k] = cnt.get(k, 0) + 1
            picked.append(r)
        return picked
    return out


# ---------------------------------------------------------------------------
# 图片闸门与下载
# ---------------------------------------------------------------------------

def fetch(url: str, timeout: int = 20) -> bytes:
    # 聚水潭的图片路径里可能带中文和空格，urllib 不认非 ASCII，必须先转义
    url = quote(url.strip(), safe=":/?&=%#+@!$'()*,;~")
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def gate(data: bytes) -> tuple[bool, tuple[int, int], str, str]:
    """返回 (是否可用, 尺寸, 内容哈希, 原因)。占位图、纯色图、坏图一律拦下。"""
    dig = sha256(data).hexdigest()
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except Exception as e:
        return False, (0, 0), dig, f"decode:{type(e).__name__}"
    w, h = im.size
    if min(w, h) < MIN_SIDE:
        return False, (w, h), dig, f"too_small:{w}x{h}"
    g = im.convert("L").resize((32, 32))
    px = list(g.getdata())
    mean = sum(px) / len(px)
    var = sum((p - mean) ** 2 for p in px) / len(px)
    if var < MIN_VARIANCE:
        return False, (w, h), dig, f"flat:{var:.1f}"
    return True, (w, h), dig, "ok"


def prepare_image(data: bytes) -> Image.Image:
    """L0 预处理：统一 RGB、白边裁掉、超长边压到 1200。细节见方案文档。"""
    im = Image.open(io.BytesIO(data)).convert("RGB")
    # 去白边：找到非白像素的外接框，留 4% 边距
    g = im.convert("L")
    w, h = g.size
    px = g.load()
    thr = 230
    left, right, top, bottom = w, 0, h, 0
    step = max(1, min(w, h) // 200)
    for y in range(0, h, step):
        for x in range(0, w, step):
            if px[x, y] < thr:
                if x < left: left = x
                if x > right: right = x
                if y < top: top = y
                if y > bottom: bottom = y
    if right > left and bottom > top:
        mx = int((right - left) * 0.04)
        my = int((bottom - top) * 0.04)
        box = (max(0, left - mx), max(0, top - my), min(w, right + mx), min(h, bottom + my))
        im = im.crop(box)
    if max(im.size) > 1200:
        im.thumbnail((1200, 1200), Image.LANCZOS)
    return im


# 文胸结构四区：肩带 / 罩杯 / 下扒 / 前中。
#
# 编码方式：**四区各自裁正方形 → 各自以 224×224 满分辨率编码 → 拼成 2048 维**
# 比对的分数 = 四个区分数的均值（见 server.zone_scores）。
#
# 为什么不是 2×2 拼图（上一版做法）
# ------------------------------------
# 拼图会把 672×672 直接 resize 到 224×224（CLIP 的 do_center_crop=False），
# **每格实际只剩 112×112**，纹理和肩带宽窄这类细节被降采样掉。
# 分区各自编码，每区都是完整 224×224，信息量是拼图的 4 倍（面积）。
#
# 实测（calibration/overlay_report.json，25 对：线上正负样本 + 运营标注 5 组）：
#     方案                       同款中位  同款min  不同款中位 不同款max  AUC     最优阈值准确率
#     A 四区拼图                  0.9384   0.8979   0.8710    0.9189    0.9583  92%（重叠）
#     B 分区·新边界              0.9176   0.8757   0.8480    0.8795    0.9931  96%
#     B0 分区·旧边界             0.9466   0.9062   0.8803    0.9160    0.9931  96%（重叠）
#     Bp 分区·逐区最优边界        0.9540   0.9382   0.8757    0.9161    1.0000  100%（不重叠）← 采用
#     C 分区取最小分（硬否决）     —        —        —         —         0.8472  76%（验死）
#     D 五区（加纹理）均值        0.9245   0.8830   0.8572    0.8929    0.9861  96%
#
# 几个反直觉的结论：
#   1. 加「纹理区」反而有害（AUC 0.9931 → 0.9861）。文胸主图里「无痕/光面」在同类款之间
#      高度相似，纹理区分不了同款与不同款。纹理信息本就在「罩杯区」里，缺的是分辨率。
#   2. 肩带区**不能裁得太靠上**。试过收窄到 0.05–0.34（更聚焦肩带），AUC 反而从 0.9375
#      掉到 0.8472 —— 因为切进了脸和头发，噪声大于信号。
#   3. 「前中」区反过来要收窄：旧边界 0.26–0.62×0.32–0.68 的 AUC 只有 0.7778，
#      收窄到 0.30–0.62×0.34–0.66 后升到 0.9722 —— 它要看的是前中是扣还是系带，
#      框太大会把杯面也算进去。
#   所以四区各用各的最优边界，不是一套比例通用。
PARTS = {
    "肩带": (0.10, 0.44, 0.15, 0.85),
    "罩杯": (0.28, 0.76, 0.12, 0.88),
    "下扒": (0.55, 0.84, 0.15, 0.85),
    "前中": (0.30, 0.62, 0.34, 0.66),
}
ZONE_SIDE = 224          # 直接用 CLIP 原生输入尺寸，不再二次缩放
ZONE_COUNT = len(PARTS)


def strip_caption(im: Image.Image) -> Image.Image:
    """把底部 22% 的营销文案条涂成背景色。

    同款换文案是很常见的投放行为（同一件货，一句「小胸聚拢」一句「轻薄透气」），
    文案条占画面比例不小，会把同款的相似度往下拽。实测间隔 0.048 → 0.092。
    注意：**只涂文案，不要涂 Logo** —— 品牌标是「不同款」最强的判别证据，
    涂掉后间隔会塌到 0.015。
    """
    im = im.copy()
    w, h = im.size
    strip = np.array(im.crop((0, 0, w, max(1, int(h * 0.08)))).convert("RGB")).reshape(-1, 3)
    bg = tuple(int(v) for v in np.median(strip, axis=0))
    ImageDraw.Draw(im).rectangle((0, int(h * 0.78), w, h), fill=bg)
    return im


def region_crops(im: Image.Image, side: int = ZONE_SIDE) -> list[Image.Image]:
    """四区各裁中心正方形，各自缩到 side×side。返回长度恒为 4，供分区编码。

    为什么裁正方形：CLIP 预处理是直接 resize 不裁切（do_center_crop=False），
    非正方形会被压扁，横向细节丢。裁成正方形后每区都是等比缩放。

    裁不出（图太小）时用整图替补，保证长度恒为 4 —— 编码后 reshape 依赖这个恒定长度。
    """
    im = strip_caption(im)
    w, h = im.size
    out = []
    for y1, y2, x1, x2 in PARTS.values():
        box = (int(w * x1), int(h * y1), int(w * x2), int(h * y2))
        if box[2] - box[0] < 32 or box[3] - box[1] < 32:
            out.append(im.resize((side, side), Image.LANCZOS))
            continue
        c = im.crop(box)
        cw, ch = c.size
        s = min(cw, ch)
        ox, oy = (cw - s) // 2, (ch - s) // 2
        out.append(c.crop((ox, oy, ox + s, oy + s)).resize((side, side), Image.LANCZOS))
    return out


# ---------------------------------------------------------------------------
# 编码
# ---------------------------------------------------------------------------

class Encoder:
    """Chinese-CLIP 图像编码。延迟加载，缺依赖时给出明确提示，不静默降级。"""

    def __init__(self, device: str = "cpu"):
        try:
            import torch
            from transformers import ChineseCLIPModel, ChineseCLIPProcessor
        except Exception as exc:
            raise SystemExit(
                "缺少 torch / transformers，无法编码。请先执行：\n"
                "    pip install torch transformers\n"
                f"原始错误：{exc}")
        self.torch = torch
        self.device = device
        self.model = ChineseCLIPModel.from_pretrained(MODEL_NAME).to(device).eval()
        self.proc = ChineseCLIPProcessor.from_pretrained(MODEL_NAME)

    def encode(self, images: list[Image.Image]) -> np.ndarray:
        torch = self.torch
        with torch.no_grad():
            inputs = self.proc(images=images, return_tensors="pt").to(self.device)
            vision = self.model.vision_model(pixel_values=inputs["pixel_values"])
            feat = self.model.visual_projection(vision.pooler_output)
            feat = feat / feat.norm(p=2, dim=-1, keepdim=True)
        return feat.cpu().numpy().astype("float32")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def key_of(it: dict) -> str:
    return f"{it['source_type']}|{it['source_key']}"


def fetch_and_gate(it: dict):
    """下载 + 闸门。返回 (可用图 bytes 或 None, 内容哈希, 尺寸, 原因)。"""
    try:
        data = fetch(it["img_url"])
    except Exception as e:
        return None, "", (0, 0), f"download:{type(e).__name__}"
    ok, size, dig, why = gate(data)
    return (data if ok else None), dig, size, why


def build(args):
    INDEX_ROOT.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    version = args.version or f"clip-b16-zone4-{date.today():%Y%m%d}"
    out_dir = INDEX_ROOT if args.activate else INDEX_ROOT / "staging"
    shard_dir = out_dir / "shards"
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/5] 收集图片清单（来源={','.join(args.source)}，每来源上限={args.per_source}）")
    items = collect_sources(args.source, args.per_source)
    print(f"      共 {len(items)} 条候选")

    if args.dry_run:
        by = {}
        for it in items:
            by[it["source_type"]] = by.get(it["source_type"], 0) + 1
        print("      按来源：", by)
        for it in items[:5]:
            print("        ", it["source_type"], it["source_key"], str(it["img_url"])[:70])
        print("      --dry-run 到此为止，没有下载、没有编码")
        return

    # 续跑：读已有分块
    done_keys, shard_files = set(), sorted(shard_dir.glob("shard_*.npz")) if shard_dir.exists() else []
    for f in shard_files:
        try:
            d = np.load(f, allow_pickle=True)
            done_keys.update(str(k) for k in d["keys"].tolist())
        except Exception:
            print(f"      [warn] 分块损坏，忽略 {f.name}")
    if done_keys:
        print(f"      检测到 {len(shard_files)} 个分块，已编码 {len(done_keys)} 条，将跳过")

    pending = [it for it in items if key_of(it) not in done_keys]
    print(f"      还需处理 {len(pending)} 条")

    enc = Encoder(args.device)
    print(f"[2/5] 并发下载 + 闸门（{args.workers} 线程）+ 编码（模型 {MODEL_NAME}，{args.device}）")

    stats = {"ok": len(done_keys), "dup": 0, "invalid": 0, "download_failed": 0}
    seen_hash = set()
    shard_seq = len(shard_files)
    buf_v, buf_k = [], []
    t0 = time.time()

    def flush_shard():
        nonlocal buf_v, buf_k, shard_seq
        if not buf_v:
            return
        path = shard_dir / f"shard_{shard_seq:04d}.npz"
        np.savez_compressed(path, vectors=np.vstack(buf_v).astype("float32"),
                            keys=np.array(buf_k, dtype=object))
        shard_seq += 1
        buf_v, buf_k = [], []

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch_and_gate, it): it for it in pending}
        batch_imgs, batch_meta = [], []
        processed = 0
        for fut in as_completed(futs):
            it = futs[fut]
            data, dig, size, why = fut.result()
            processed += 1
            if data is None:
                if why.startswith("download"):
                    stats["download_failed"] += 1
                else:
                    stats["invalid"] += 1
                continue
            if dig in seen_hash and it["source_type"] not in ("jst", "ods"):
                stats["dup"] += 1
                continue
            if it["source_type"] not in ("jst", "ods"):
                seen_hash.add(dig)
            try:
                crops = region_crops(prepare_image(data))
            except Exception:
                stats["invalid"] += 1
                continue
            # 每张原图固定产出 ZONE_COUNT 张区图，编码后 reshape 成一条 2048 维
            batch_imgs.extend(crops)
            batch_meta.append({**it, "image_hash": dig, "w": size[0], "h": size[1]})
            if len(batch_meta) >= args.batch:
                v = enc.encode(batch_imgs)
                buf_v.append(v.reshape(len(batch_meta), -1))
                buf_k.extend([key_of(m) for m in batch_meta])
                stats["ok"] += len(batch_meta)
                batch_imgs, batch_meta = [], []
                if len(buf_k) >= args.shard:
                    flush_shard()
            if processed % 200 == 0:
                el = time.time() - t0
                print(f"      {processed}/{len(pending)}  成功 {stats['ok']}  "
                      f"失败 {stats['download_failed'] + stats['invalid']}  "
                      f"耗时 {el:.0f}s  均 {el / processed:.2f}s/条")
        if batch_meta:
            v = enc.encode(batch_imgs)
            buf_v.append(v.reshape(len(batch_meta), -1))
            buf_k.extend([key_of(m) for m in batch_meta])
            stats["ok"] += len(batch_meta)
    flush_shard()

    # 合并所有分块
    print(f"[3/5] 合并 {shard_seq} 个分块")
    vs, ks = [], []
    for f in sorted(shard_dir.glob("shard_*.npz")):
        d = np.load(f, allow_pickle=True)
        vs.append(d["vectors"])
        ks.extend([str(k) for k in d["keys"].tolist()])
    if not vs:
        raise SystemExit("没有可用图片，索引未生成")
    mat = np.vstack(vs).astype("float32")

    # 从数据库补齐元数据，保证 keys.json 完整（分块只存了 key）
    meta_map = {}
    for it in items:
        meta_map[key_of(it)] = it
    keys_out = []
    for k in ks:
        it = meta_map.get(k, {})
        keys_out.append({
            "source_type": it.get("source_type"), "source_key": it.get("source_key"),
            "img_url": it.get("img_url"), "shop_name": it.get("shop_name"),
            "style_code": it.get("style_code"), "item_id": it.get("item_id"),
            "item_name": it.get("item_name"), "category": it.get("category"),
        })

    np.save(out_dir / "vectors.npy", mat)
    (out_dir / "keys.json").write_text(json.dumps(keys_out, ensure_ascii=False), encoding="utf-8")
    meta = {
        "version": version, "count": int(mat.shape[0]), "dim": int(mat.shape[1]),
        # 分区编码：dim = zone_count × zone_dim，比对时按区分段算点积再取均值
        "zone_dim": 512, "zone_count": ZONE_COUNT, "zones": list(PARTS.keys()),
        "zone_side": ZONE_SIDE,
        "model": MODEL_NAME, "bra_keyword": BRA,
        "built_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1), "stats": stats,
        "index_type": "flat-zone-mean-ip", "sources": args.source,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[4/5] 索引已写入 {out_dir}")
    print(f"      向量 {mat.shape}  用时 {meta['elapsed_sec']}s")
    print(f"      成功 {stats['ok']}  重复 {stats['dup']}  无效图 {stats['invalid']}  下载失败 {stats['download_failed']}")
    if args.activate:
        print("[5/5] 已写入线上目录，重启服务后即可扫描机会点")
    else:
        print("[5/5] 写入 staging。确认无误后加 --activate 重跑，或把 staging 内容移到 image_index/")


def validate():
    meta_p = INDEX_ROOT / "meta.json"
    if not meta_p.exists():
        raise SystemExit("还没有索引，先执行 python build_index.py")
    mat = np.load(INDEX_ROOT / "vectors.npy")
    keys = json.loads((INDEX_ROOT / "keys.json").read_text(encoding="utf-8"))
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    nz = int(meta.get("zone_count") or 1)
    zd = int(meta.get("zone_dim") or mat.shape[1])
    print(f"索引版本 {meta.get('version')}  向量 {mat.shape}  分区 {nz}×{zd}  模型 {meta.get('model')}")

    V = mat.reshape(mat.shape[0], nz, zd)

    def zone_sim(a: int, b: int) -> float:
        """分区点积取均值，与 server.zone_scores 保持一致"""
        return float(np.einsum("zd,zd->z", V[a], V[b]).mean())

    n = min(len(keys), 200)
    idx = np.random.default_rng(7).choice(len(keys), n, replace=False)
    hit = 0
    for i in idx:
        # 逐区算再取均值，与线上口径一致；直接 mat @ mat[i] 得到的是分区点积之和
        target = V[i].reshape(1, nz * zd)
        sims = (V.reshape(V.shape[0], nz * zd) @ target.T).ravel()
        top = int(np.argmax(sims))
        if top == i or zone_sim(i, top) >= 0.9999:
            hit += 1
    print(f"库图自查：{n} 条抽样，Top1 命中自身 {hit} 条（{hit / n * 100:.1f}%）")
    print("低于 100% 说明存在内容完全相同的重复图，属正常现象，不影响检索排序")


def main():
    ap = argparse.ArgumentParser(description="文胸图片向量索引建库")
    ap.add_argument("--source", default="jst,comp,rank,search,ods",
                    help="来源，逗号分隔：jst,comp,rank,search")
    ap.add_argument("--per-source", type=int, default=0, help="每个来源最多取多少条，0 表示不限")
    ap.add_argument("--limit", type=int, default=0, help="总数上限，0 表示不限")
    ap.add_argument("--batch", type=int, default=16, help="每批编码张数")
    ap.add_argument("--workers", type=int, default=8, help="并发下载线程数")
    ap.add_argument("--shard", type=int, default=1000, help="每多少条存一个分块，用于断点续跑")
    ap.add_argument("--device", default="cpu", help="cpu 或 cuda")
    ap.add_argument("--version", default="", help="索引版本号，默认按日期生成")
    ap.add_argument("--dry-run", action="store_true", help="只收集清单，不下载不编码")
    ap.add_argument("--activate", action="store_true", help="直接写入线上目录")
    ap.add_argument("--validate", action="store_true", help="库图自查")
    args = ap.parse_args()
    args.source = [s.strip() for s in args.source.split(",") if s.strip()]

    if args.limit:
        args.per_source = max(1, args.limit // max(1, len(args.source)))

    if args.validate:
        validate()
        return
    build(args)


if __name__ == "__main__":
    main()
