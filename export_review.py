# -*- coding: utf-8 -*-
"""导出「疑似漏判」核对表：单文件 HTML，图片内联，可离线打开、可直接发给运营。

核对的对象是：图分没判成已有同款、但标题几乎逐条一致的那批市场款。
运营逐条点「同一款 / 不同款」，最后把结论 JSON 拷回来，用来校准标题信号该不该置信。

用法：
    .venv\\Scripts\\python.exe export_review.py
    .venv\\Scripts\\python.exe export_review.py --title-flag title_same
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
from datetime import date
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

import pymysql
import yaml
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "review"
CACHE_DIR = OUT_DIR / "cache"

PLACEHOLDER = (
    "data:image/svg+xml;utf8,"
    + quote(
        '<svg xmlns="http://www.w3.org/2000/svg" width="300" height="300">'
        '<rect width="300" height="300" fill="#f3f4f4"/>'
        '<path d="M110 140c0-22 12-34 30-34 12 0 17 7 20 12 3-5 8-12 20-12 18 0 30 12 30 34" '
        'stroke="#b9c0bd" stroke-width="4" fill="none" stroke-linecap="round"/>'
        '<path d="M110 150c0 22 12 34 30 34 10 0 17-5 20-17 3 12 10 17 20 17 18 0 30-12 30-34" '
        'stroke="#b9c0bd" stroke-width="4" fill="none" stroke-linecap="round"/>'
        "</svg>"
    )
)


def conn():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["mysql"]
    return pymysql.connect(
        host=cfg["host"], port=int(cfg.get("port", 3306)), user=cfg["user"],
        password=cfg["password"], database=cfg.get("database", "yingd"),
        charset="utf8mb4", cursorclass=pymysql.cursors.DictCursor,
    )


def fetch_image(url: str, key: str) -> bytes | None:
    """带磁盘缓存，失败返回 None（不抛，核对表不能因为一张图挂掉）。"""
    if not url:
        return None
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    f = CACHE_DIR / (key + ".jpg")
    if f.exists() and f.stat().st_size > 512:
        return f.read_bytes()
    try:
        req = Request(url, headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
            "Referer": "https://item.taobao.com/",
        })
        data = urlopen(req, timeout=12).read()
        im = Image.open(io.BytesIO(data)).convert("RGB")
        # 统一压到 300 内，白底，JPEG 78：一张约 20KB，36 条三图也就 2MB 出头
        im.thumbnail((300, 300), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=78, optimize=True)
        out = buf.getvalue()
        f.write_bytes(out)
        return out
    except Exception:
        return None


def data_uri(raw: bytes | None) -> str:
    if not raw:
        return PLACEHOLDER
    return "data:image/jpeg;base64," + base64.b64encode(raw).decode()


def esc(s) -> str:
    return (str(s) if s is not None else "").replace("&", "&amp;").replace("<", "&lt;") \
        .replace(">", "&gt;").replace('"', "&quot;")


def jparse(v, dflt=None):
    if v is None:
        return dflt
    if isinstance(v, (dict, list)):
        return v
    try:
        return json.loads(v)
    except Exception:
        return dflt


def short_style(code: str, n: int = 26) -> str:
    """聚水潭款号后面挂着一串'产品明细1件裸货价品牌标费'，只留可读部分。"""
    if not code:
        return ""
    head = code.split("产品明细")[0]
    return head if head else code[:n]


TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>疑似漏判核对表 · __N__ 条</title>
<style>
  :root {
    --ink:#1c2321; --ink-2:#4a5450; --ink-3:#7c8783; --line:#e3e7e6;
    --bg:#f7f8f8; --card:#fff; --accent:#2f6b52; --warn:#a26a00; --warn-bg:#fdf6e7;
  }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--ink);
    font:14px/1.6 -apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; }
  .wrap { max-width:1180px; margin:0 auto; padding:24px 20px 120px; }
  h1 { font-size:21px; margin:0 0 6px; font-weight:660; }
  .lead { color:var(--ink-2); font-size:13px; margin:0 0 4px; }
  .lead b { color:var(--ink); }
  .bar { position:sticky; top:0; z-index:9; background:rgba(247,248,248,.94);
    border-bottom:1px solid var(--line); padding:10px 20px; margin:0 -20px 18px;
    display:flex; gap:12px; align-items:center; flex-wrap:wrap; font-size:13px; }
  .bar .spacer { flex:1; }
  .prog { font-variant-numeric:tabular-nums; }
  button { font:inherit; border:1px solid var(--line); background:var(--card);
    border-radius:8px; padding:6px 13px; cursor:pointer; }
  button.primary { background:var(--accent); color:#fff; border-color:var(--accent); }
  .card { background:var(--card); border:1px solid var(--line); border-radius:12px;
    padding:14px 16px 12px; margin-bottom:14px; }
  .hd { display:flex; gap:9px; align-items:center; flex-wrap:wrap; margin-bottom:12px; }
  .hd .spacer { flex:1; }
  .no { color:var(--ink-3); font-variant-numeric:tabular-nums; }
  .shop { font-weight:620; }
  .pill { font-size:12px; padding:2px 9px; border-radius:99px; background:#eef1f0;
    color:var(--ink-2); white-space:nowrap; }
  .pill.strong { background:var(--warn-bg); color:var(--warn); }
  .trio { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:14px; }
  .col { min-width:0; }
  .cl { font-size:12px; color:var(--ink-3); margin-bottom:6px; display:flex;
    gap:6px; align-items:baseline; }
  .cl b { color:var(--ink); font-variant-numeric:tabular-nums; }
  .shot { aspect-ratio:1/1; background:#f1f3f2; border-radius:9px; overflow:hidden;
    border:1px solid var(--line); }
  .shot img { width:100%; height:100%; object-fit:cover; display:block; }
  .ti { font-size:12.5px; line-height:1.45; margin-top:6px; color:var(--ink);
    display:-webkit-box; -webkit-line-clamp:3; -webkit-box-orient:vertical; overflow:hidden; }
  .sid { font-size:11.5px; color:var(--ink-3); margin-top:3px; }
  .fbar { display:flex; gap:14px; align-items:center; flex-wrap:wrap;
    margin-top:12px; padding-top:10px; border-top:1px dashed var(--line); font-size:12.5px; }
  .fbar .spacer { flex:1; }
  .fbar .ask { color:var(--ink-2); font-weight:600; }
  .fbar label { display:inline-flex; gap:5px; align-items:center; cursor:pointer; }
  .fbar .jst { color:var(--ink-3); }
  .card.done { opacity:.62; }
  .sum { position:fixed; left:0; right:0; bottom:0; background:var(--card);
    border-top:1px solid var(--line); padding:10px 20px; display:flex; gap:12px;
    align-items:center; font-size:13px; box-shadow:0 -4px 16px rgba(0,0,0,.04); }
  .sum .spacer { flex:1; }
  textarea { width:100%; height:130px; font:12px/1.5 Consolas,monospace;
    border:1px solid var(--line); border-radius:8px; padding:8px; display:none;
    margin-top:10px; resize:vertical; }
  @media (max-width:820px) {
    .trio { grid-template-columns:1fr; }
    .wrap { padding:16px 12px 130px; }
  }
</style></head>
<body><div class="wrap">
  <h1>疑似漏判核对表 · __N__ 条</h1>
  <p class="lead">这批市场款<b>图分没判成「已有同款」</b>，但标题几乎逐字一致。逐条看：<b>我店那张图</b>和<b>市场那张图</b>是不是同一款。</p>
  <p class="lead">判「同一款」= 现在分档判错了，我店其实已有；判「不同款」= 确实是空白，可以跟。</p>

  <div class="bar">
    <span class="prog" id="prog">已判 0 / __N__</span>
    <span style="color:var(--ink-3)">批次 __RUN__</span>
    <span class="spacer"></span>
    <button id="btnSame">未判的全部标为同一款</button>
    <button id="btnClear">清空</button>
    <button class="primary" id="btnOut">生成结论</button>
  </div>

__CARDS__

  <textarea id="out" readonly placeholder="点「生成结论」后，把这里的内容拷回来"></textarea>
</div>

<div class="sum">
  <span id="tally">同一款 0 · 不同款 0 · 看不清 0</span>
  <span class="spacer"></span>
  <span style="color:var(--ink-3)">结论按 id 记录，可直接回写校准集</span>
</div>

<script>
const TOTAL = __N__;
const FLAG = "__FLAG__";
const cards = Array.from(document.querySelectorAll(".card"));
const out = document.getElementById("out");

function state() {
  const same = [], diff = [], unsure = [];
  cards.forEach(function (c) {
    const sel = c.querySelector("input[type=radio]:checked");
    if (!sel) return;
    const item = { id: Number(c.dataset.id), flag: c.dataset.flag };
    if (sel.value === "same") same.push(item);
    else if (sel.value === "diff") diff.push(item);
    else unsure.push(item);
  });
  return { same: same, diff: diff, unsure: unsure };
}

function refresh() {
  const s = state();
  const n = s.same.length + s.diff.length + s.unsure.length;
  document.getElementById("prog").textContent = "已判 " + n + " / " + TOTAL;
  document.getElementById("tally").textContent =
    "同一款 " + s.same.length + " · 不同款 " + s.diff.length + " · 看不清 " + s.unsure.length;
  cards.forEach(function (c) {
    c.classList.toggle("done", !!c.querySelector("input[type=radio]:checked"));
  });
}

document.addEventListener("change", function (e) {
  if (e.target.type === "radio") refresh();
});

document.getElementById("btnSame").onclick = function () {
  if (!confirm("把所有还没判的条目都标成「同一款」？")) return;
  cards.forEach(function (c) {
    if (!c.querySelector("input[type=radio]:checked")) {
      c.querySelector("input[value=same]").checked = true;
    }
  });
  refresh();
};

document.getElementById("btnClear").onclick = function () {
  document.querySelectorAll("input[type=radio]").forEach(function (r) { r.checked = false; });
  refresh();
};

document.getElementById("btnOut").onclick = function () {
  const s = state();
  const payload = {
    run_id: "__RUN__",
    exported_at: new Date().toLocaleString("zh-CN"),
    title_flag: FLAG,
    total: TOTAL,
    summary: { same: s.same.length, diff: s.diff.length, unsure: s.unsure.length },
    same: s.same,
    diff: s.diff,
    unsure: s.unsure
  };
  out.style.display = "block";
  out.value = JSON.stringify(payload, null, 2);
  out.select();
  try { document.execCommand("copy"); } catch (e) {}
  out.scrollIntoView({ behavior: "smooth", block: "center" });
};

refresh();
</script>
</body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--title-flag", default="suspected",
                    choices=["suspected", "title_same", "title_like"])
    ap.add_argument("--limit", type=int, default=200)
    args = ap.parse_args()

    cn = conn()
    cur = cn.cursor()
    cur.execute("SELECT run_id FROM yingd.selection_opportunities ORDER BY id DESC LIMIT 1")
    row = cur.fetchone()
    if not row:
        sys.exit("还没有扫描记录，先在页面上跑一次扫描")
    run_id = row["run_id"]

    where = ["owner_id=%s", "run_id=%s"]
    params: list = ["u_local", run_id]
    if args.title_flag == "suspected":
        where.append("own_title_flag IN ('title_same','title_like')")
        where.append("opportunity_type <> 'already_covered'")
    else:
        where.append("own_title_flag=%s")
        params.append(args.title_flag)
    # 标题分高的排前面：最可能真漏判的先看
    cur.execute(
        f"""SELECT id, opportunity_type, market_shop_name, market_title, market_img_url,
                   market_sales, market_rank_no, hot_reason, own_best_title, own_best_img_url,
                   own_best_item_id, own_best_source_key, own_best_score, own_title_score,
                   own_title_flag, own_title_json, jst_best_style_code, jst_best_score,
                   priority_score
            FROM yingd.selection_opportunities
            WHERE {' AND '.join(where)}
            ORDER BY own_title_score DESC, own_best_score DESC
            LIMIT %s""",
        params + [args.limit],
    )
    rows = cur.fetchall()
    print(f"批次 {run_id}，取到 {len(rows)} 条")

    cards = []
    for i, r in enumerate(rows, 1):
        tj = jparse(r.get("own_title_json"), {}) or {}
        tag = "标题几乎逐字一致" if r["own_title_flag"] == "title_same" else "标题高度相似"
        strong = " strong" if r["own_title_flag"] == "title_same" else ""

        m_img = data_uri(fetch_image(r.get("market_img_url"), f"m{r['id']}"))
        b_img = data_uri(fetch_image(r.get("own_best_img_url"), f"b{r['id']}"))
        t_img = data_uri(fetch_image(tj.get("img_url"), f"t{r['id']}"))

        sales = f"销量 {r['market_sales']:,}" if r.get("market_sales") else ""
        rank = f"榜单第 {r['market_rank_no']}" if r.get("market_rank_no") else ""
        meta = " · ".join(x for x in [r.get("market_shop_name"), sales, rank] if x)

        cards.append(f"""
<section class="card" data-id="{r['id']}" data-flag="{esc(r['own_title_flag'])}">
  <div class="hd">
    <span class="no">#{i}</span>
    <span class="shop">{esc(r.get('market_shop_name') or '')}</span>
    <span class="meta">{esc(sales)}{(' · ' + esc(rank)) if rank else ''}</span>
    <span class="spacer"></span>
    <span class="pill">图分 {round(float(r['own_best_score'] or 0)*100, 1)}%</span>
    <span class="pill{strong}">{tag} {round(float(r['own_title_score'] or 0)*100, 1)}%</span>
  </div>

  <div class="trio">
    <div class="col">
      <div class="cl">市场爆款</div>
      <div class="shot"><img src="{m_img}" alt=""></div>
      <div class="ti">{esc(r.get('market_title') or '')}</div>
    </div>
    <div class="col">
      <div class="cl">我店·图分最像 <b>{round(float(r['own_best_score'] or 0)*100, 1)}%</b></div>
      <div class="shot"><img src="{b_img}" alt=""></div>
      <div class="ti">{esc(r.get('own_best_title') or '')}</div>
      <div class="sid">{esc(r.get('own_best_item_id') or r.get('own_best_source_key') or '')}</div>
    </div>
    <div class="col">
      <div class="cl">我店·标题最像 <b>{round(float(r['own_title_score'] or 0)*100, 1)}%</b></div>
      <div class="shot"><img src="{t_img}" alt=""></div>
      <div class="ti">{esc(tj.get('title') or '')}</div>
      <div class="sid">{esc(tj.get('source_key') or '')}</div>
    </div>
  </div>

  <div class="fbar">
    <span class="ask">这两条是同一款吗？</span>
    <label><input type="radio" name="a{r['id']}" value="same"> 同一款（我店已有，判定错了）</label>
    <label><input type="radio" name="a{r['id']}" value="diff"> 不同款（确实是空白，可跟）</label>
    <label><input type="radio" name="a{r['id']}" value="unsure"> 看不清</label>
    <span class="spacer"></span>
    <span class="jst">聚水潭可做款：{esc(short_style(r.get('jst_best_style_code')) or '无')}
      {('· ' + str(round(float(r['jst_best_score'])*100, 1)) + '%') if r.get('jst_best_score') is not None else ''}</span>
  </div>
</section>""")

    html = (TEMPLATE
            .replace("__CARDS__", "\n".join(cards))
            .replace("__N__", str(len(rows)))
            .replace("__RUN__", run_id)
            .replace("__FLAG__", args.title_flag))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"suspected_{len(rows)}_{date.today():%Y%m%d}.html"
    out_path.write_text(html, encoding="utf-8")
    size = out_path.stat().st_size / 1024 / 1024
    print(f"已生成 {out_path}")
    print(f"体积 {size:.2f} MB，图片 {len(rows) * 3} 张（内联，可离线打开）")


if __name__ == "__main__":
    main()
