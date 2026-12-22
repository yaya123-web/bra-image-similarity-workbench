# -*- coding: utf-8 -*-
"""
天猫文胸选品工作台 · 后端服务
=============================================
单文件 FastAPI 服务，职责边界：

  1. 鉴权：从 Authorization: Bearer <token> 解析出 owner_id，前端无法伪造。
  2. 隔离：所有 selection_ 私有表的读写强制注入 WHERE owner_id = 当前用户。
  3. 只读业务表：bi_tmp / wanpan / yingd 中的现有表只 SELECT，不写不改。
  4. 图片只存 URL，不下载图片入库。
  5. 相似度分只是排序依据，不等于同款结论。

启动：
    python server.py
或：
    run.cmd
"""
from __future__ import annotations

import contextvars
import csv
import hashlib
import io
import json
import math
import os
import re
import secrets
import sys
import time
import uuid
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from typing import Any, Iterable, Optional
from urllib.parse import unquote, quote, urlsplit, urlunsplit

import pymysql
import yaml
from fastapi import Body, Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, "config.yaml")
# 2026-12-12 索引切换（环境变量 WB_INDEX，默认原索引，可随时切回）：
#   image_index         原 DINOv2 768维（线上默认，投影裁判 AUC 0.918）
#   image_index_metric  DINOv2 投影 256维（实验用）
#   image_index_dinov3  DINOv3 ViT-L 1024维（2026-12-12 建库，供人工判定对比）
# 注意：DINOv3 索引的 key 顺序与 V2 不同，V2 投影裁判必须禁用，
# 否则按位置取向量会张冠李戴——见下方 IS_DINOV3 判定。
def _read_active_index() -> str:
    """环境变量没传时，以 active_index.txt 为准（switch_index.bat 写它）。

    2026-12-15 踩过：守护重启时 WB_INDEX 没带上，服务悄悄退回旧的 DINOv2 索引，
    页面上的校准版本、阈值全对不上。
    """
    try:
        v = open(os.path.join(BASE_DIR, "active_index.txt"), encoding="utf-8").read().strip()
        return v or "image_index_dinov3"
    except Exception:
        return "image_index_dinov3"


_INDEX_NAME = (os.environ.get("WB_INDEX") or "").strip() or _read_active_index()
INDEX_DIR = os.path.join(BASE_DIR, _INDEX_NAME)
IS_DINOV3 = "dinov3" in _INDEX_NAME.lower()

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------

DEFAULT_CONFIG: dict[str, Any] = {
    "app": {
        "host": "127.0.0.1",
        "port": 8848,
        "read_only": False,
        # 本机试用模式下如果不配 auth.tokens，可用这个 owner 身份单机运行；留空表示关闭。
        "local_owner_id": "",
        "local_display_name": "本机运营",
    },
    "auth": {"tokens": []},
    "mysql": {},
    "category": {
        # 文胸类目筛选：各来源的类目字段都是包含匹配，兼容“少女文胸 / 文胸套装”等子路径
        "bra_keyword": "文胸",
        "paths": [],
    },
    "watch": {
        "check_interval_days": 15,   # 排查周期
        "growth_days": 7,            # 近 N 天涨速窗口
        "growth_min_sales": 20,      # 涨速榜最低销量门槛
        "new_window_days": 7,        # 首屏「新上的款」回看天数（供应链非每日建款 + 数据 T+1）
    },
    "scoring": {
        "weights": {
            "growth": 0.30,
            "sales": 0.20,
            "price": 0.15,
            "similarity": 0.20,
            "competition": 0.15,
        },
        "recommend": {"follow": 3.6, "watch": 2.6},
        "require_judgement_for_follow": False,
    },
    "opportunity": {
        # 爆款口径：两口径合并去重
        "rank_top": 300,          # 生意参谋文胸类目排名前 N（2026-12-16 运营：100→300 看整榜）
        "sales_min": 1000,        # 竞店爆款：最新采集日销量 >= N
        # 竞店新品分层门槛：按预估上架天数分档，按累计付款人数卡
        "new_15d_min": 100,       # 2026-12-17 运营加：上架 <=15 天：付款人数 >= 100 也纳入
        "new_30d_min": 200,       # 上架 <=30 天：付款人数 >= 200 才进对标看板
        "new_60d_min": 600,       # 上架 31-60 天：付款人数 >= 600；>60 天不算新品
        # 双模型精排（2026-12-10）：DINOv2 全库粗排 + C-RADIOv4 对 Top1 精排。
        # 纯 CPU 无法全量建 C-RADIO 索引（90-180分钟），故只对 Top1 对精排。
        # 实测纯CPU下 C-RADIOv4 精排 1082 对要约 2 小时（编码慢，非下载），
        # 默认关闭以保证扫描可用（27秒）。模型/代码/已缓存分数都保留，
        # 需要时把此项改 true 或扫描请求体传 enable_radio_rerank=true。
        "enable_radio_rerank": False,
        # 经验模型：用人工校准数据训练的逻辑回归判同款，随判定积累自动更新。
        # 关闭/加载失败时自动退回纯阈值 0.94。重训：python train_same_classifier.py
        "enable_experience_model": True,
        # 双轨制同款裁判：主索引用原DINOv2找相似/分档，投影索引(AUC 0.91)只判同款。
        # 关闭时退回经验模型/纯阈值。投影阈值独立标定，不跟主阈值走。
        "enable_metric_judge": True,
        "metric_same_threshold": 0.925,
        # 库图自查短路：查询图本身就在库里（同图）时直接判同款，跳过所有裁判。
        # 文档标准 0.9999，但实测同图是 0.9992/0.9996（有浮点误差），用 0.999 才不漏。
        "exact_same_threshold": 0.999,
        # DINOv3 索引模式下的同款阈值（1063对金标准标定），仅 WB_INDEX=image_index_dinov3 时用
        "dinov3_same_threshold": 0.77,
        # 聚水潭分级候选池：清晰池最高分低于此值时，才纳入低质小图兜底；
        # 低质候选默认扣这个惩罚分，避免抢 Top1。
        "jst_clear_fallback_thr": 0.85,
        "jst_low_penalty": 0.02,
        "radio_weight": 0.30,     # 融合分 = (1-w)*DINOv2 + w*C-RADIOv4
        # 融合分专用阈值：70条金标准校准，最优 0.970(F1 .826/精确 .864/召回 .792)。
        # 注意融合分尺度比 DINOv2 高，不能沿用 0.94 —— 那会有 14 个误判(精确仅 .61)。
        "fused_same_threshold": 0.97,
        "fused_similar_threshold": 0.93,
        #
        # ---- 阈值必须和「索引怎么编码」配套，改一个就要重定另一个 ----
        #
        # 当前索引：DINOv2-base 整图 768 维，patch 平均池化（dinov2-pm-20261208）
        #   · 整图而不是切四个区：DINOv2 是自监督训练，主体会自然突出，
        #     不需要像 CLIP 那样人工切分区来避开人脸/背景/文案。
        #   · patch 平均而不是 CLS：CLS 是一个全局向量，会被最显著的区域（人脸、大字）主导；
        #     256 个 patch 平均后任何一块都压不过其他块（21 对 AUC 0.917 → 0.976）。
        #     注意是「全部 patch 平均」最好，不是「只取中心」——只取中心会切掉边缘产品细节。
        #
        # 运营 2026-12-08 15:50–15:56 在页面上亲手判了 59 条（19 同款 / 40 不同款），
        # 这批是当前 DINO 尺度下的真实判定（之前的 21 条是旧 CLIP 索引尺度，不可比）：
        #   0.86   准确率 37.3% / precision 33.3% / recall 94.7%   ← 太松，误判一大片
        #   0.90   准确率 54.2% / precision 40.9% / recall 94.7%
        #   0.92   准确率 67.8% / precision 50.0% / recall 89.5%
        #   0.94   准确率 86.4% / precision 86.7% / recall 68.4%   ← 取这个
        #   0.96   准确率 76.3% / precision 100%  / recall 26.3%   ← 太严，漏太多
        #
        # 他的判定规律很清楚：0.948 以上判同款，0.941 以下判不同款，分界在 0.945 附近。
        # 取 0.94 是因为曲线在这一点准确率最高。
        #
        # 历史（已作废，不要再参考）：CLIP 三区/四区/方形拼图那套最高只到
        #   准确率 73.9% / recall 57.1%。换 DINO 后全部重标定。
        "same_threshold": 0.77,
        # 相邻档位分界：>= 此分且 < same 视为「有相似的」，仍算机会点
        "similar_threshold": 0.5,
        "high_similar_threshold": 0.65,   # 微调索引空间：高度相似下界（新空间标定）   # DINO 尺度下不同款中位 0.765
        # 近邻间隔门槛：**不启用（0）**
        # 同一款在多个店卖时，我店池里有大量相似链接，Top5 分数都高、margin 天然小，
        # 而这恰恰是同款（批量铺货）。抽 12 条被 margin 挡掉的全部是真同款。
        # 字段保留，便于以后需要时收紧。
        "margin_min": 0.0,
        # 我店最近邻取几个。Top 之间高度同质化（实测 Top1–Top5 分差只有 0.6%–1.7%），
        # 取少了只看到"一片模糊带"、看不到真正不同的那几组。
        # 展示时会把互相相似度 >= 0.96 的合并成一组（同款多链接）。
        "own_top_n": 8,
        # 我店比对范围：留空数组 = 索引里全部 ods 店铺。
        # 运营 2026-12-06 要求「先依照猫人官旗店的来，古今和欧迪芬这些店先不放」。
        "own_shops": ["miiow猫人官方旗舰店"],
        # 聚水潭可做款门槛。比对用「我店 Top1 款」而不是市场款 —— 聚水潭是本店供应链，
        # 拿别家拍的图去比必然分低，会误判成"没货"。
        # 2026-12-14：聚水潭改成「结构0.4+纹理0.6」融合分后整体抬高，按同等通过率折算，
        # 0.80 改 0.85（纯结构 77% -> 融合 0.85 约 76%）
        "jst_min": 0.68,   # v4 空间 结构0.9+颜色0.1 标定（12-18：recall 43.7% / fpr 9.4%；AUC 0.8669）
        "jst_top_n": 5,
        # 跨口径去重：榜单与竞店是两套 item_id，同款商品会在两边各出现一次
        "dedup_threshold": 0.975,
    },
    "similarity": {
        "min_score": 0.50,
        "top_k": 50,
        "aggregate_show": 50,
        # 仅作缺省值；实际以 /api/system/status 返回的索引 meta 为准
        "index_version": "dinov2-pm-20261208",
        "model_name": "facebook/dinov2-base",
    },
}


def deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config() -> dict:
    if not os.path.exists(CONFIG_PATH):
        print(f"[致命] 找不到配置文件：{CONFIG_PATH}")
        print("       请把 config.yaml.example 复制为 config.yaml 并填写 MySQL 连接信息。")
        sys.exit(1)
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        user_cfg = yaml.safe_load(f) or {}
    cfg = deep_merge(DEFAULT_CONFIG, user_cfg)
    if not cfg.get("mysql", {}).get("host"):
        print("[致命] config.yaml 缺少 mysql.host")
        sys.exit(1)
    return cfg


CFG = load_config()

# ---------------------------------------------------------------------------
# 数据库连接：每个请求一个连接，挂在 contextvar 上
# ---------------------------------------------------------------------------

_conn: contextvars.ContextVar[Optional[pymysql.connections.Connection]] = contextvars.ContextVar(
    "wb_conn", default=None
)


def _new_conn() -> pymysql.connections.Connection:
    my = CFG["mysql"]
    return pymysql.connect(
        host=my["host"],
        port=int(my.get("port", 3306)),
        user=my["user"],
        password=my["password"],
        charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor,
        autocommit=my.get("autocommit", True),
        connect_timeout=int(my.get("connect_timeout", 10)),
        read_timeout=int(my.get("read_timeout", 60)),
        write_timeout=int(my.get("write_timeout", 60)),
    )


def conn() -> pymysql.connections.Connection:
    c = _conn.get()
    if c is None:
        raise RuntimeError("数据库连接未初始化")
    return c


def rows(sql: str, args: Iterable | None = None) -> list[dict]:
    with conn().cursor() as cur:
        cur.execute(sql, tuple(args or ()))
        return cur.fetchall()


def one(sql: str, args: Iterable | None = None) -> Optional[dict]:
    r = rows(sql, args)
    return r[0] if r else None


def scalar(sql: str, args: Iterable | None = None) -> Any:
    r = one(sql, args)
    return list(r.values())[0] if r else None


def run(sql: str, args: Iterable | None = None) -> int:
    """执行写操作。read_only 模式下直接拦截，避免误写业务库。"""
    if CFG["app"].get("read_only"):
        raise HTTPException(503, detail={"error": {"code": "READ_ONLY", "message": "当前为只读模式，写操作已禁用"}})
    with conn().cursor() as cur:
        return cur.execute(sql, tuple(args or ()))


def is_write_sql(sql: str) -> bool:
    head = sql.lstrip().split(None, 1)[0].upper() if sql.strip() else ""
    return head in ("INSERT", "UPDATE", "DELETE", "REPLACE", "CREATE", "ALTER", "DROP", "TRUNCATE")


def private(sql: str, args: Iterable | None = None) -> list[dict]:
    """私有表查询守卫：SQL 里必须出现 owner_id，否则直接报错，防止漏隔离。"""
    if "owner_id" not in sql:
        raise RuntimeError(f"私有表查询缺少 owner_id 约束：{sql[:80]}")
    return rows(sql, args)


@contextmanager
def tx():
    c = conn()
    # 扫描这类长计算可能让请求级连接超过 MySQL wait_timeout 而断开，
    # begin 时报 InterfaceError(0,'')。开事务前先 ping，断了就重连一次。
    try:
        c.ping(reconnect=True)
    except Exception:
        c = _new_conn()
        _conn.set(c)
    c.begin()
    try:
        yield c
        c.commit()
    except Exception:
        try:
            c.rollback()
        except Exception:
            pass
        raise


def fmt_dt(v: Any) -> Optional[str]:
    if v is None:
        return None
    if isinstance(v, datetime):
        return v.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(v, date):
        return v.strftime("%Y-%m-%d")
    return str(v)


def enc_img_url(u):
    """把图片 URL 里的中文等字符编码成 percent-encoding，保留 URL 结构。

    聚水潭主图 URL 形如 ...png?name=MR191邻感产品明细1#1，query 里带中文。
    浏览器能自动编码显示，但 Python urllib / 部分下载器对非 ASCII 会直接报错，
    所以在输出层统一编码：前端照样显示，后端比对也能直接用。
    """
    if not isinstance(u, str) or not u:
        return u
    try:
        s = urlsplit(u)
        # query / path 里都可能有非 ASCII；只编码未编码过的部分，避免重复编码 %XX
        path = quote(s.path, safe="/%:@!$&'()*+,;=~-._")
        query = quote(s.query, safe="=&%:@!$'()*+,;/~-._")
        return urlunsplit((s.scheme, s.netloc, path, query, s.fragment))
    except Exception:
        return u


def row_out(r: dict) -> dict:
    """统一把 date / datetime / Decimal 转成 JSON 友好类型。"""
    from decimal import Decimal

    out = {}
    for k, v in r.items():
        if k == "owner_id":
            continue  # 归属由服务端掌握，前端不需要
        if isinstance(v, Decimal):
            out[k] = float(v)
        elif isinstance(v, (date, datetime)):
            out[k] = fmt_dt(v)
        elif isinstance(v, str) and (k.endswith("_img_url") or k == "img_url" or k == "image_url"):
            out[k] = enc_img_url(v)   # 图片 URL 统一编码，见 enc_img_url
        else:
            out[k] = v
    return out


# ---------------------------------------------------------------------------
# 鉴权
# ---------------------------------------------------------------------------

bearer = HTTPBearer(auto_error=False)

TOKENS: dict[str, dict] = {}
for t in CFG.get("auth", {}).get("tokens") or []:
    tk = (t or {}).get("token")
    if tk:
        TOKENS[tk] = {
            "owner_id": str(t.get("owner_id") or "").strip(),
            "display_name": str(t.get("display_name") or "运营"),
        }

LOCAL_OWNER = str(CFG["app"].get("local_owner_id") or "").strip()


class Strict(BaseModel):
    """所有请求体都禁止额外字段：owner_id 之类的越权字段会直接 422，不会被静默丢弃。"""
    model_config = ConfigDict(extra="forbid")


class User(BaseModel):
    owner_id: str
    display_name: str

    @property
    def owner_key(self) -> str:
        # 只暴露脱敏标识：取 owner_id 的短哈希，前端不需要也不应该知道完整 owner_id
        import hashlib
        return "u_" + hashlib.sha256(self.owner_id.encode("utf-8")).hexdigest()[:6]


def mask_owner_from_request(request: Request) -> bool:
    host = (request.client.host if request.client else "") or ""
    return host in ("127.0.0.1", "::1", "localhost")


def current_user(
    request: Request,
    cred: Optional[HTTPAuthorizationCredentials] = Depends(bearer),
) -> User:
    if cred and cred.scheme.lower() == "bearer" and cred.credentials:
        info = TOKENS.get(cred.credentials)
        if not info or not info["owner_id"]:
            raise HTTPException(401, detail={"error": {"code": "INVALID_TOKEN", "message": "Token 无效或已停用"}})
        return User(owner_id=info["owner_id"], display_name=info["display_name"])
    if LOCAL_OWNER and mask_owner_from_request(request):
        return User(owner_id=LOCAL_OWNER, display_name=CFG["app"].get("local_display_name", "本机运营"))
    raise HTTPException(401, detail={"error": {"code": "UNAUTHORIZED", "message": "缺少或无效的访问令牌"}})


def guard_no_owner_in_body(payload: Any) -> None:
    """拒绝任何试图从前端指定 owner_id 的请求，隔离口径不留后门。"""
    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k.lower() in ("owner_id", "ownerid", "owner"):
                    raise HTTPException(400, detail={"error": {
                        "code": "OWNER_FORBIDDEN",
                        "message": "owner_id 由服务端根据 Token 推导，请求中不允许传入"}})
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(payload)


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------

def api_error(status: int, code: str, message: str, details: Any = None) -> HTTPException:
    return HTTPException(status, detail={"error": {"code": code, "message": message, "details": details}})


def page_args(page: int, page_size: int) -> tuple[int, int]:
    page = max(1, int(page or 1))
    page_size = min(100, max(1, int(page_size or 20)))
    return page, page_size


def bra_like() -> str:
    kw = str(CFG["category"].get("bra_keyword") or "文胸")
    return f"%{kw}%"


def log_action(user: User, action_type: str, target_type: str, target_id: str | None,
               from_value: str | None = None, to_value: str | None = None,
               detail: dict | None = None, request_id: str | None = None) -> None:
    try:
        run(
            """INSERT INTO yingd.selection_action_logs
               (owner_id, action_type, target_type, target_id, from_value, to_value, detail_json, request_id)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s)""",
            (user.owner_id, action_type, target_type, target_id, from_value, to_value,
             json.dumps(detail or {}, ensure_ascii=False), request_id or str(uuid.uuid4())),
        )
    except Exception as exc:  # 日志失败不能影响主流程
        print(f"[warn] 操作日志写入失败：{exc}")


def growth_note(data_days: int, comparable: int, max_delta: int) -> str:
    """涨速为 0 时要说清原因，不能让人以为是功能坏了。"""
    if comparable == 0:
        return f"竞店表目前只有 {data_days} 个采集日，没有同一商品跨两天的记录，算不出涨速"
    if max_delta <= 0:
        return (f"有 {comparable} 个商品跨天可比，但两天的销量采集值完全相同，"
                f"算不出增量；等采集值出现变化后自动生效")
    return ""


def next_check_from(d: date | None = None) -> date:
    base = d or date.today()
    return base + timedelta(days=int(CFG["watch"].get("check_interval_days", 15)))


# ---------------------------------------------------------------------------
# FastAPI 应用
# ---------------------------------------------------------------------------

app = FastAPI(title="天猫文胸选品工作台", version="1.0.0", docs_url="/api/docs", openapi_url="/api/openapi.json")


@app.middleware("http")
async def db_session(request: Request, call_next):
    token = None
    try:
        if request.url.path.startswith("/api"):
            # 查询串里出现 owner_id 一律拒绝，隔离口径不留后门
            if any(k.lower() in ("owner_id", "ownerid") for k in request.query_params.keys()):
                return JSONResponse(status_code=400, content={"error": {
                    "code": "OWNER_FORBIDDEN",
                    "message": "owner_id 由服务端根据 Token 推导，不允许通过参数传入"}})
            token = _conn.set(_new_conn())
        response = await call_next(request)
        return response
    except HTTPException:
        raise
    except pymysql.err.OperationalError as exc:
        print(f"[db] OperationalError {exc.args[0]}: {exc.args[1] if len(exc.args) > 1 else ''}")
        return JSONResponse(status_code=503, content={"error": {
            "code": "DB_UNAVAILABLE", "message": "数据库连接失败，请检查 config.yaml 与网络"}})
    except pymysql.err.ProgrammingError as exc:
        print(f"[db] ProgrammingError {exc.args[0]}: {exc.args[1] if len(exc.args) > 1 else ''}")
        return JSONResponse(status_code=500, content={"error": {
            "code": "DB_SQL_ERROR", "message": "SQL 执行失败，详情见服务端控制台"}})
    finally:
        c = _conn.get()
        if c is not None:
            try:
                c.close()
            except Exception:
                pass
            _conn.reset(token)


@app.exception_handler(HTTPException)
async def http_exc_handler(request: Request, exc: HTTPException):
    detail = exc.detail
    if isinstance(detail, dict) and "error" in detail:
        body = detail
    else:
        body = {"error": {"code": f"HTTP_{exc.status_code}", "message": str(detail)}}
    return JSONResponse(status_code=exc.status_code, content=body)


# --------------------------- 系统 ---------------------------

@app.get("/api/health")
def health():
    return {"ok": True, "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}


@app.get("/api/me")
def me(user: User = Depends(current_user)):
    return {
        "display_name": user.display_name,
        "owner_key": user.owner_key,
        "modules": ["new_products", "competitors", "candidates", "benchmark"],
        "read_only": bool(CFG["app"].get("read_only")),
    }


def index_status() -> dict:
    meta = os.path.join(INDEX_DIR, "meta.json")
    if not os.path.exists(meta):
        return {"ready": False, "version": None, "count": 0, "built_at": None}
    try:
        with open(meta, "r", encoding="utf-8") as f:
            m = json.load(f)
        return {"ready": True, **m}
    except Exception:
        return {"ready": False, "version": None, "count": 0, "built_at": None}


@app.get("/api/system/status")
def system_status(user: User = Depends(current_user)):
    db_ok, db_msg, version = True, "ok", None
    try:
        version = scalar("SELECT VERSION() AS v")
    except Exception as exc:
        db_ok, db_msg = False, type(exc).__name__
    st = index_status()
    return {
        "db": {"ok": db_ok, "message": db_msg, "version": version},
        "image_index": st,
        "model": {
            "name": CFG["similarity"]["model_name"],
            "configured": st.get("ready", False),
            "note": "索引未建时检索接口返回 503，不返回伪造分数",
        },
    }


@app.get("/api/system/config")
def system_config(user: User = Depends(current_user)):
    return {
        "category": {
            "bra_keyword": CFG["category"].get("bra_keyword"),
            "paths": CFG["category"].get("paths", []),
        },
        "watch": CFG["watch"],
        "scoring": CFG["scoring"],
        "opportunity": CFG["opportunity"],
        "similarity": {
            "min_score": CFG["similarity"].get("min_score"),
            "top_k": CFG["similarity"].get("top_k"),
            "weights": CFG["similarity"].get("weights"),
            "index_version": CFG["similarity"].get("index_version"),
        },
        "sources": [
            {"key": "comp", "name": "竞店爆款"},
            {"key": "rank", "name": "生意参谋"},
            {"key": "search", "name": "竞店新品"},
            {"key": "jst", "name": "聚水潭（我家）"},
        ],
    }


# --------------------------- 首屏 ---------------------------

@app.get("/api/today")
def today(user: User = Depends(current_user), d: Optional[str] = Query(None, alias="date")):
    today_d = date.fromisoformat(d) if d else date.today()
    bra = bra_like()

    # 1) 最近新上的款
    # 时间字段说明（都验过，别再混）：
    #   dt         数仓分区业务日期，比 realtime 滞后 2 天，最大只到 T-2 → 不能判断上新
    #   created_at 每天凌晨 6:43 的 ETL 落地时间戳，同一批全表同值 → 只能看数据新鲜度
    #   created    聚水潭商品建款时间（SKU 逐行对齐，同款可能多个值，取 MIN）→ 这才是上新时间
    # 窗口用 7 天而不是「今天」：供应链不是每天建款，且数据 T+1 落地，用 today 恒为 0。
    new_window = int(CFG.get("watch", {}).get("new_window_days") or 7)
    since_d = today_d - timedelta(days=new_window - 1)
    new_items = rows(
        """SELECT t.style_code, t.supplier_name, t.brand, t.category, t.image_url,
                  t.first_dt, t.last_dt
           FROM (
             SELECT i_id AS style_code, MAX(vc_name) AS supplier_name, MAX(brand) AS brand,
                    MAX(remark) AS category, MAX(pic) AS image_url,
                    DATE(MIN(NULLIF(created, ''))) AS first_dt,
                    DATE(MAX(NULLIF(modified, ''))) AS last_dt
             FROM wanpan.jst_dwd_mall_item
             WHERE remark LIKE %s AND remark NOT LIKE %s AND i_id NOT LIKE %s
             GROUP BY i_id
           ) t
           WHERE t.first_dt >= %s AND t.first_dt <= %s
           ORDER BY t.first_dt DESC, t.style_code DESC""",
        (bra, "下架%", "下架%", since_d, today_d),
    )
    synced_at = scalar("SELECT MAX(created_at) AS c FROM wanpan.jst_dwd_mall_item")

    # i_id 是 SKU 级编码，同款会因包装规格（1件/1套/礼盒装）拆成多条，
    # 所以不能拿 i_id 条数当「上了几个款」。按清洗后的款号再收一遍。
    seen_new: dict[str, dict] = {}
    for it in new_items:
        code = clean_style_code(it.get("style_code"))
        raw = it.get("style_code")
        prev = seen_new.get(code)
        if prev is None:
            it["style_code_raw"] = raw
            it["style_code"] = code
            seen_new[code] = it
            continue
        if str(it.get("first_dt") or "") < str(prev.get("first_dt") or ""):
            prev["first_dt"] = it.get("first_dt")
        if not prev.get("image_url") and it.get("image_url"):
            prev["image_url"] = it["image_url"]
    new_items = sorted(
        seen_new.values(),
        key=lambda x: (str(x.get("first_dt") or ""), str(x.get("style_code") or "")),
        reverse=True,
    )
    new_total = len(new_items)
    new_items = new_items[:20]

    # 2) 到期该排查的竞品
    due = private(
        """SELECT id AS watch_id, source_type, source_key, item_id, shop_name, img_url,
                  current_price, current_sales, last_collected_at, next_check_date
           FROM yingd.selection_watchlist
           WHERE owner_id = %s AND status = 'active' AND next_check_date <= %s
           ORDER BY next_check_date ASC
           LIMIT 20""",
        (user.owner_id, today_d),
    )

    # 3) 近 N 天涨速快的竞品（按销量差排序）
    gd = int(CFG["watch"].get("growth_days", 7))
    since = today_d - timedelta(days=gd)
    fast = rows(
        """SELECT item_id, MAX(shop_name) AS shop_name, MAX(item_title) AS item_title,
                  MAX(img_url) AS img_url,
                  MAX(CASE WHEN stat_date = (SELECT MAX(stat_date) FROM yingd.tb_comp_shop_goods) THEN sales_num END) AS cur_sales,
                  MIN(sales_num) AS min_sales,
                  MAX(stat_date) AS last_date
           FROM yingd.tb_comp_shop_goods
           WHERE keyword LIKE %s AND stat_date >= %s
           GROUP BY item_id
           HAVING cur_sales IS NOT NULL AND min_sales IS NOT NULL
              AND (cur_sales - min_sales) >= %s
           ORDER BY (cur_sales - min_sales) DESC
           LIMIT 20""",
        (bra, since, int(CFG["watch"].get("growth_min_sales", 20))),
    )

    # 4) 候选池待处理
    pend = private(
        """SELECT candidate_code, product_name, image_url, status, potential_score,
                  highlight, differentiation, updated_at
           FROM yingd.selection_candidates
           WHERE owner_id = %s AND status = 'pending'
           ORDER BY COALESCE(potential_score, 0) DESC, updated_at DESC
           LIMIT 20""",
        (user.owner_id,),
    )

    for x in due:
        x["is_overdue"] = bool(x.get("next_check_date") and x["next_check_date"] < today_d)

    # 5) 最近一次扫描里还没处理的机会点
    last_run = scalar("SELECT run_id FROM yingd.selection_opportunities WHERE owner_id=%s "
                      "ORDER BY id DESC LIMIT 1", (user.owner_id,))
    opp_items, opp_total = [], 0
    if last_run:
        opp_total = scalar(
            """SELECT COUNT(*) AS c FROM yingd.selection_opportunities
               WHERE owner_id=%s AND run_id=%s AND status='new'
                 AND opportunity_type <> 'already_covered'""",
            (user.owner_id, last_run)) or 0
        opp_items = private(
            """SELECT id, market_source_type, market_item_id, market_shop_name, market_title,
                      market_img_url, market_price, market_sales, market_rank_no,
                      own_best_score, match_level, jst_best_style_code, jst_best_score,
                      opportunity_type, priority_score
               FROM yingd.selection_opportunities
               WHERE owner_id=%s AND run_id=%s AND status='new'
                 AND opportunity_type <> 'already_covered'
               ORDER BY COALESCE(priority_score,0) DESC LIMIT 20""",
            (user.owner_id, last_run))

    data_days = scalar(
        "SELECT COUNT(DISTINCT stat_date) AS c FROM yingd.tb_comp_shop_goods WHERE keyword LIKE %s",
        (bra,)) or 0
    comparable = scalar(
        """SELECT COUNT(*) AS c FROM (
             SELECT item_id FROM yingd.tb_comp_shop_goods
             WHERE keyword LIKE %s GROUP BY item_id HAVING COUNT(DISTINCT stat_date) >= 2
           ) t""", (bra,)) or 0
    max_delta = scalar(
        """SELECT COALESCE(MAX(mx - mn), 0) AS d FROM (
             SELECT item_id, MIN(sales_num) mn, MAX(sales_num) mx
             FROM yingd.tb_comp_shop_goods WHERE keyword LIKE %s
             GROUP BY item_id HAVING COUNT(DISTINCT stat_date) >= 2
           ) t""", (bra,)) or 0

    return {
        "date": today_d.isoformat(),
        "data_days": data_days,
        "new_products": {
            "count": new_total,
            "items": [row_out(r) for r in new_items],
            "window_days": new_window,
            "since": since_d.isoformat(),
            "synced_at": str(synced_at) if synced_at else None,
            "note": f"按聚水潭建款时间 created 统计近 {new_window} 天，不含「下架」款",
        },
        "due_checks": {"count": len(due), "items": [row_out(r) for r in due]},
        "fast_growth": {
            "count": len(fast),
            "items": [row_out(r) for r in fast],
            "note": growth_note(data_days, comparable, max_delta),
        },
        "pending_candidates": {"count": len(pend), "items": [row_out(r) for r in pend]},
        "opportunities": {
            "count": opp_total,
            "items": [row_out(r) for r in opp_items],
            "run_id": last_run,
            "note": "" if last_run else "还没有跑过机会点扫描，去「对标看板」点「重新扫描」",
            "type_names": TYPE_NAME,
        },
    }


# --------------------------- 上新监控 ---------------------------

@app.get("/api/new-products")
def new_products(
    user: User = Depends(current_user),
    page: int = 1,
    page_size: int = 20,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    updated_before_days: Optional[int] = None,
    is_hit: Optional[bool] = None,
    is_processed: Optional[bool] = None,
    keyword: Optional[str] = None,
    sort: str = "newest",
    include_offline: bool = False,
):
    page, page_size = page_args(page, page_size)
    bra = bra_like()
    where = ["t.last_dt IS NOT NULL"]
    args: list[Any] = [bra]
    if not include_offline:
        # 聚水潭把停售款命名成「下架xxx」，默认不占上新列表的位置
        where.append("COALESCE(t.is_offline,0)=0")

    if date_from:
        where.append("t.last_dt >= %s")
        args.append(date.fromisoformat(date_from))
    if date_to:
        where.append("t.last_dt <= %s")
        args.append(date.fromisoformat(date_to))
    if updated_before_days:
        where.append("t.last_dt <= %s")
        args.append(date.today() - timedelta(days=int(updated_before_days)))
    if keyword:
        where.append("(t.style_code LIKE %s OR t.supplier_name LIKE %s OR t.brand LIKE %s)")
        args += [f"%{keyword}%"] * 3
    if is_hit is not None:
        where.append("COALESCE(s.is_hit,0) = %s")
        args.append(1 if is_hit else 0)
    if is_processed is not None:
        where.append("COALESCE(s.is_processed,0) = %s")
        args.append(1 if is_processed else 0)

    order_map = {
        "newest": "t.first_dt DESC, t.last_dt DESC, t.style_code ASC",
        "dt_desc": "t.last_dt DESC, t.style_code ASC",
        "dt_asc": "t.last_dt ASC, t.style_code ASC",
    }
    order = order_map.get(sort, order_map["newest"])
    # 2026-12-11 款号归一去重：源表 i_id 带费用行尾巴，同一款被拆成
    # "MR1-TES319"（无图老数据）+ "MR1-TES319产品明细1件...（有图）"等多条，
    # 展示时都被 clean_style_code 洗成同一款号，页面看起来是重复。
    # 做法：按款号主干(字母数字横杠)分组，组内优先选「有图且改动最新」的一条做代表；
    # 建款/改动日期仍取组内的 min/max，信息不丢。
    base = f"""
      FROM (
        SELECT style_code, supplier_name, brand, category, image_url, is_offline,
               first_dt_all AS first_dt, last_dt_all AS last_dt
        FROM (
          SELECT REGEXP_SUBSTR(REGEXP_REPLACE(i_id, '^下架', ''), '^[A-Za-z0-9-]+') AS style_code,
                 (i_id LIKE '下架%%') AS is_offline,
                 vc_name AS supplier_name, brand, remark AS category, pic AS image_url,
                 DATE(created) AS first_dt, DATE(modified) AS last_dt,
                 ROW_NUMBER() OVER (
                   PARTITION BY REGEXP_SUBSTR(REGEXP_REPLACE(i_id, '^下架', ''), '^[A-Za-z0-9-]+')
                   ORDER BY (pic IS NOT NULL AND pic<>'') DESC, modified DESC, created ASC
                 ) AS rn,
                 MIN(DATE(created)) OVER (PARTITION BY REGEXP_SUBSTR(REGEXP_REPLACE(i_id, '^下架', ''), '^[A-Za-z0-9-]+')) AS first_dt_all,
                 MAX(DATE(modified)) OVER (PARTITION BY REGEXP_SUBSTR(REGEXP_REPLACE(i_id, '^下架', ''), '^[A-Za-z0-9-]+')) AS last_dt_all
          FROM wanpan.jst_dwd_mall_item
          WHERE remark LIKE %s AND i_id REGEXP '^(下架)?[A-Za-z0-9]'
        ) g
        WHERE rn = 1
      ) t
      LEFT JOIN yingd.selection_new_product_states s
             ON s.owner_id = %s AND s.style_code = t.style_code
      WHERE {' AND '.join(where)}
    """
    # 注意参数顺序：子查询的 bra 在最前，然后是 join 的 owner_id
    args_ordered = [bra, user.owner_id] + args[1:]

    total = scalar(f"SELECT COUNT(*) AS c {base}", args_ordered) or 0
    data = rows(
        f"""SELECT t.style_code, t.first_dt, t.last_dt, t.supplier_name, t.brand, t.category,
                   t.image_url,
                   COALESCE(s.is_hit,0) AS is_hit,
                   COALESCE(s.is_processed,0) AS is_processed,
                   s.note, s.update_dt
            {base}
            ORDER BY {order}
            LIMIT %s OFFSET %s""",
        args_ordered + [page_size, (page - 1) * page_size],
    )
    items = []
    for r in data:
        raw = r["style_code"]
        r = row_out(r)
        r["source_type"] = "jst"
        # source_key 必须留原始 i_id：索引里的 jst 键、状态表、候选池都按它关联
        r["source_key"] = raw
        r["style_code_raw"] = raw
        r["style_code"] = clean_style_code(raw)
        items.append(r)
    return {
        "items": items, "total": total, "page": page, "page_size": page_size,
        "note": "一行对应一个聚水潭 SKU 编码，同一款可能因包装规格（1件/1套/礼盒装）出现多行",
    }


class NewProductState(Strict):
    is_hit: Optional[bool] = None
    is_processed: Optional[bool] = None
    note: Optional[str] = None


@app.patch("/api/new-products/{style_code}/state")
def patch_new_product(style_code: str, body: NewProductState, user: User = Depends(current_user)):
    payload = body.model_dump(exclude_none=True)
    guard_no_owner_in_body(payload)
    exists = scalar(
        "SELECT COUNT(*) AS c FROM yingd.selection_new_product_states WHERE owner_id=%s AND style_code=%s",
        (user.owner_id, style_code),
    )
    if exists:
        sets, args = [], []
        if "is_hit" in payload:
            sets.append("is_hit=%s"); args.append(1 if payload["is_hit"] else 0)
        if "is_processed" in payload:
            sets.append("is_processed=%s"); args.append(1 if payload["is_processed"] else 0)
        if "note" in payload:
            sets.append("note=%s"); args.append(payload["note"])
        if not sets:
            return {"ok": True, "changed": 0}
        args += [user.owner_id, style_code]
        n = run(f"UPDATE yingd.selection_new_product_states SET {', '.join(sets)} WHERE owner_id=%s AND style_code=%s", args)
    else:
        n = run(
            """INSERT INTO yingd.selection_new_product_states
               (owner_id, style_code, source_key, update_dt, is_hit, is_processed, note)
               VALUES (%s,%s,%s,%s,%s,%s,%s)""",
            (user.owner_id, style_code, f"jst:{style_code}", date.today(),
             1 if payload.get("is_hit") else 0,
             1 if payload.get("is_processed") else 0,
             payload.get("note")),
        )
    log_action(user, "status", "new_product", style_code, detail=payload)
    return {"ok": True, "changed": n}


class AddCandidateBody(Strict):
    highlight: str = ""
    similarity_type: Optional[str] = None
    is_no_return: bool = False


@app.post("/api/new-products/{style_code}/candidate")
def new_product_to_candidate(style_code: str, body: AddCandidateBody, user: User = Depends(current_user)):
    guard_no_owner_in_body(body.model_dump())
    src = one(
        """SELECT i_id AS style_code, MAX(vc_name) AS supplier, MAX(brand) AS brand,
                  MAX(remark) AS category, MAX(pic) AS image_url, MAX(sale_price) AS price
           FROM wanpan.jst_dwd_mall_item WHERE i_id=%s GROUP BY i_id""",
        (style_code,),
    )
    if not src:
        raise api_error(404, "NEW_PRODUCT_NOT_FOUND", f"聚水潭没有款号 {style_code}")
    dup = scalar(
        "SELECT candidate_code FROM yingd.selection_candidates WHERE owner_id=%s AND source_type='jst' AND source_key=%s",
        (user.owner_id, style_code),
    )
    if dup:
        raise api_error(409, "ALREADY_IN_CANDIDATE", "该款已在候选池", {"candidate_code": dup})

    code = str(uuid.uuid4())
    run(
        """INSERT INTO yingd.selection_candidates
           (owner_id, candidate_code, source_type, source_key, item_id, style_code,
            product_name, image_url, highlight, similarity_type, is_no_return, status)
           VALUES (%s,%s,'jst',%s,%s,%s,%s,%s,%s,%s,%s,'pending')""",
        (user.owner_id, code, style_code, style_code, style_code,
         (src.get("brand") or "") + " " + (src.get("category") or ""),
         src.get("image_url"), body.highlight or "", body.similarity_type,
         1 if body.is_no_return else 0),
    )
    log_action(user, "import", "candidate", code, to_value="pending", detail={"from": "new_product"})
    return {"ok": True, "candidate_code": code}


def csv_response(filename: str, header: list[str], data: list[list]) -> StreamingResponse:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(header)
    w.writerows(data)
    content = "\ufeff" + buf.getvalue()  # BOM 让 Excel 正确识别 UTF-8
    return StreamingResponse(
        iter([content.encode("utf-8")]),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/new-products/export")
def export_new_products(
    user: User = Depends(current_user),
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    keyword: Optional[str] = None,
    include_offline: bool = False,
):
    bra = bra_like()
    where, args = ["1=1"], [bra, user.owner_id]
    if not include_offline:
        where.append("t.style_code NOT LIKE '下架%%'")
    if date_from:
        where.append("t.last_dt >= %s"); args.append(date.fromisoformat(date_from))
    if date_to:
        where.append("t.last_dt <= %s"); args.append(date.fromisoformat(date_to))
    if keyword:
        where.append("(t.style_code LIKE %s OR t.brand LIKE %s)")
        args += [f"%{keyword}%"] * 2
    data = rows(
        f"""SELECT t.style_code, t.first_dt, t.last_dt, t.supplier_name, t.brand, t.category,
                   COALESCE(s.is_hit,0) hit, COALESCE(s.is_processed,0) proc, s.note
            FROM (SELECT i_id style_code, MAX(vc_name) supplier_name, MAX(brand) brand,
                         MAX(remark) category,
                         DATE(MIN(NULLIF(created,''))) first_dt,
                         DATE(MAX(NULLIF(modified,''))) last_dt
                  FROM wanpan.jst_dwd_mall_item WHERE remark LIKE %s GROUP BY i_id) t
            LEFT JOIN yingd.selection_new_product_states s
                   ON s.owner_id=%s AND s.style_code=t.style_code
            WHERE {' AND '.join(where)}
            ORDER BY t.last_dt DESC LIMIT 5000""",
        args,
    )
    return csv_response(
        f"new_products_{date.today():%Y%m%d}.csv",
        ["款号", "原始编码", "建款日期", "最近改动", "供应商", "品牌", "类目", "爆款", "已处理", "备注"],
        [[clean_style_code(r["style_code"]), r["style_code"], fmt_dt(r["first_dt"]), fmt_dt(r["last_dt"]),
          r["supplier_name"], r["brand"], r["category"], r["hit"], r["proc"], r["note"]] for r in data],
    )


# --------------------------- 市场竞品库 ---------------------------

def competitor_union(sources: list[str]) -> tuple[str, list]:
    """把三张市场表拼成统一的列表视图。null 字段按各表实际情况补齐，不编造。"""
    bra = bra_like()
    parts, args = [], []
    if "comp" in sources:
        parts.append("""SELECT 'comp' AS source_type, item_id AS source_key, item_id,
                               shop_name, item_title AS item_name, item_url, img_url AS image_url,
                               keyword AS category, price, sales_num, NULL AS pay_buyers,
                               stat_date AS collected_at, sales_raw
                        FROM yingd.tb_comp_shop_goods WHERE keyword LIKE %s""")
        args.append(bra)
    if "rank" in sources:
        parts.append("""SELECT 'rank' AS source_type, item_id AS source_key, item_id,
                               shop_name, item_title AS item_name, item_url, img_url AS image_url,
                               category_name AS category, NULL AS price, NULL AS sales_num,
                               pay_buyers, stat_date AS collected_at, NULL AS sales_raw
                        FROM yingd.sc_market_rank WHERE category_name LIKE %s""")
        args.append(bra)
    if "search" in sources:
        # 竞店新品（tb_jingdian_xinpin），取代旧的 tb_search_goods。
        # 注意：UNION 派生表的列名取自第一个 SELECT，所以每个 NULL 都必须带显式别名，
        # 否则只筛 search 时多个裸 NULL 都叫 "NULL"，MySQL 报 1060 Duplicate column
        # name 'NULL'（2026-12-10 竞品库点「竞店新品」报 DB_UNAVAILABLE 的根因）。
        parts.append("""SELECT 'search' AS source_type, item_id AS source_key, item_id,
                               shop_name, item_title AS item_name, item_url, img_url AS image_url,
                               keyword AS category, price, sales_num,
                               NULL AS pay_buyers, stat_date AS collected_at, sales_raw
                        FROM yingd.tb_jingdian_xinpin WHERE keyword LIKE %s""")
        args.append(bra)
    if not parts:
        raise api_error(400, "NO_SOURCE", "source_type 至少要选一个")
    return " UNION ALL ".join(parts), args


@app.get("/api/competitors")
def competitors(
    user: User = Depends(current_user),
    page: int = 1,
    page_size: int = 20,
    source_type: Optional[str] = None,
    keyword: Optional[str] = None,
    shop_name: Optional[str] = None,
    price_min: Optional[float] = None,
    price_max: Optional[float] = None,
    sales_min: Optional[int] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    sort: str = "sales_desc",
    watch_status: str = "all",
):
    page, page_size = page_args(page, page_size)
    sources = [s.strip() for s in (source_type or "rank,search").split(",") if s.strip()]
    union, args = competitor_union(sources)

    where = ["1=1"]
    if keyword:
        where.append("(t.item_name LIKE %s OR t.category LIKE %s)")
        args += [f"%{keyword}%"] * 2
    if shop_name:
        where.append("t.shop_name LIKE %s"); args.append(f"%{shop_name}%")
    if price_min is not None:
        where.append("t.price >= %s"); args.append(price_min)
    if price_max is not None:
        where.append("t.price <= %s"); args.append(price_max)
    if sales_min is not None:
        where.append("COALESCE(t.sales_num,0) >= %s"); args.append(sales_min)
    if date_from:
        where.append("t.collected_at >= %s"); args.append(date.fromisoformat(date_from))
    if date_to:
        where.append("t.collected_at <= %s"); args.append(date.fromisoformat(date_to))
    if watch_status == "watched":
        where.append("w.id IS NOT NULL")
    elif watch_status == "unwatched":
        where.append("w.id IS NULL")

    order_map = {
        "sales_desc": "COALESCE(t.sales_num,0) DESC",
        "price_asc": "COALESCE(t.price, 999999) ASC",
        "price_desc": "COALESCE(t.price, -1) DESC",
        "date_desc": "t.collected_at DESC",
    }
    order = order_map.get(sort, order_map["sales_desc"])

    base = f"""
      FROM ({union}) t
      LEFT JOIN yingd.selection_watchlist w
             ON w.owner_id = %s AND w.source_type = t.source_type AND w.source_key = t.source_key
      WHERE {' AND '.join(where)}
    """
    args_ordered = args + [user.owner_id]

    total = scalar(f"SELECT COUNT(*) AS c {base}", args_ordered) or 0
    data = rows(
        f"""SELECT t.source_type, t.source_key, t.item_id, NULL AS style_code, t.shop_name,
                   t.item_name, t.item_url, t.image_url, t.category, t.price, t.sales_num,
                   t.sales_raw, t.pay_buyers, t.collected_at,
                   (w.id IS NOT NULL) AS is_watched, w.next_check_date, w.status AS watch_status
            {base}
            ORDER BY {order}
            LIMIT %s OFFSET %s""",
        args_ordered + [page_size, (page - 1) * page_size],
    )
    out = [row_out(r) for r in data]

    return {"items": out, "total": total, "page": page, "page_size": page_size}


class ImportRow(Strict):
    source_type: str
    shop_name: Optional[str] = None
    keyword: Optional[str] = None
    item_id: Optional[str] = None
    item_name: Optional[str] = None
    item_url: Optional[str] = None
    image_url: Optional[str] = None
    price: Optional[float] = None
    sales_num: Optional[int] = None
    pay_buyers: Optional[int] = None
    collected_at: Optional[str] = None


class ImportBody(Strict):
    items: list[ImportRow] = Field(default_factory=list)


@app.post("/api/competitors/import")
async def import_competitors(
    request: Request,
    user: User = Depends(current_user),
    file: Optional[UploadFile] = File(None),
):
    """
    支持两种形态：
      1) multipart 上传 CSV（首行表头）
      2) application/json 传 {"items": [...]}
    两者都按 source_type + source_key 去重更新，逐行返回失败原因。
    """
    payloads: list[dict] = []
    ctype = (request.headers.get("content-type") or "").lower()

    if file is not None:
        raw = await file.read()
        text = raw.decode("utf-8-sig", errors="replace")
        reader = csv.DictReader(io.StringIO(text))
        for r in reader:
            payloads.append({k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in r.items() if k})
    elif "application/json" in ctype:
        body = await request.json()
        guard_no_owner_in_body(body)
        payloads = body.get("items") or []
    else:
        raise api_error(400, "UNSUPPORTED_BODY", "请上传 CSV 或提交 JSON items")

    if len(payloads) > 1000:
        raise api_error(400, "TOO_MANY_ROWS", "单次最多导入 1000 条")

    batch_id = f"imp_{datetime.now():%Y%m%d_%H%M%S}"
    inserted = updated = failed = 0
    errors: list[dict] = []

    for idx, raw in enumerate(payloads, start=1):
        try:
            item = ImportRow(**{k: (v if v not in ("", None) else None) for k, v in raw.items()
                                if k in ImportRow.model_fields})
            if not item.image_url:
                raise ValueError("图片URL为空")
            if not item.source_type:
                raise ValueError("source_type 为空")
            key = item.item_id or f"s:{abs(hash(item.image_url)) % (10 ** 12)}"
            collected = date.fromisoformat(item.collected_at) if item.collected_at else date.today()
            exists = scalar(
                """SELECT id FROM yingd.selection_watchlist
                   WHERE owner_id=%s AND source_type=%s AND source_key=%s""",
                (user.owner_id, item.source_type, key),
            )
            if exists:
                run(
                    """UPDATE yingd.selection_watchlist
                       SET shop_name=%s, img_url=%s, category_name=%s, current_price=%s,
                           current_sales=%s, last_collected_at=%s
                       WHERE owner_id=%s AND id=%s""",
                    (item.shop_name, item.image_url, item.keyword, item.price,
                     item.sales_num, collected, user.owner_id, exists),
                )
                updated += 1
            else:
                run(
                    """INSERT INTO yingd.selection_watchlist
                       (owner_id, source_type, source_key, item_id, item_url, shop_name, img_url,
                        category_name, current_price, current_sales, last_collected_at, next_check_date, status)
                       VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'active')""",
                    (user.owner_id, item.source_type, key, item.item_id, item.item_url,
                     item.shop_name, item.image_url, item.keyword, item.price, item.sales_num,
                     collected, next_check_from(collected)),
                )
                inserted += 1
        except Exception as exc:
            failed += 1
            if len(errors) < 50:
                errors.append({"row": idx, "reason": str(exc)})

    log_action(user, "import", "batch", batch_id,
               detail={"total": len(payloads), "inserted": inserted, "updated": updated, "failed": failed})
    return {"batch_id": batch_id, "total": len(payloads), "inserted": inserted,
            "updated": updated, "failed": failed, "errors": errors}


class BatchItem(Strict):
    source_type: str
    source_key: str


class BatchBody(Strict):
    items: list[BatchItem]
    action: str
    payload: dict = Field(default_factory=dict)


def fetch_source_item(source_type: str, source_key: str) -> Optional[dict]:
    if source_type == "comp":
        r = one("""SELECT item_id, shop_name, item_title AS name, item_url, img_url, keyword AS category,
                          price, sales_num, NULL AS pay_buyers, stat_date
                   FROM yingd.tb_comp_shop_goods WHERE item_id=%s ORDER BY stat_date DESC LIMIT 1""", (source_key,))
    elif source_type == "rank":
        r = one("""SELECT item_id, shop_name, item_title AS name, item_url, img_url, category_name AS category,
                          NULL AS price, NULL AS sales_num, pay_buyers, stat_date
                   FROM yingd.sc_market_rank WHERE item_id=%s ORDER BY stat_date DESC LIMIT 1""", (source_key,))
    elif source_type == "search":
        # 竞店新品：source_key 就是 item_id（与 competitor_union / 扫描口径一致）。
        # 2026-12-10 修复：旧代码还查 tb_search_goods 并按 MD5(img_url) 匹配，
        # 导致加入关注夹时找不到商品 → "来源商品不存在" → 批量失败。
        r = one("""SELECT item_id, shop_name, item_title AS name, item_url, img_url,
                          keyword AS category, price, sales_num, sales_raw,
                          NULL AS pay_buyers, stat_date
                   FROM yingd.tb_jingdian_xinpin WHERE item_id=%s
                   ORDER BY stat_date DESC LIMIT 1""", (source_key,))
    elif source_type == "jst":
        r = one("""SELECT i_id AS item_id, NULL AS shop_name, name, NULL AS item_url, pic AS img_url,
                          remark AS category, sale_price AS price, NULL AS sales_num, NULL AS pay_buyers,
                          DATE(NULLIF(created, '')) AS stat_date
                   FROM wanpan.jst_dwd_mall_item WHERE i_id=%s
                   ORDER BY created_at DESC, dt DESC LIMIT 1""", (source_key,))
    else:
        r = None
    return r


@app.post("/api/competitors/batch")
def competitor_batch(body: BatchBody, user: User = Depends(current_user)):
    guard_no_owner_in_body(body.model_dump())
    if len(body.items) > 500:
        raise api_error(400, "TOO_MANY_ROWS", "单次最多 500 条")
    action = body.action
    if action not in ("watch", "unwatch", "snapshot", "candidate", "check_done"):
        raise api_error(400, "BAD_ACTION", f"不支持的动作：{action}")

    results = []
    for it in body.items:
        try:
            if action == "watch":
                src = fetch_source_item(it.source_type, it.source_key)
                if not src:
                    raise ValueError("来源商品不存在")
                exists = scalar(
                    """SELECT id FROM yingd.selection_watchlist
                       WHERE owner_id=%s AND source_type=%s AND source_key=%s""",
                    (user.owner_id, it.source_type, it.source_key))
                if exists:
                    run("""UPDATE yingd.selection_watchlist
                           SET status='active', next_check_date=%s WHERE owner_id=%s AND id=%s""",
                        (next_check_from(), user.owner_id, exists))
                    results.append({"source_key": it.source_key, "ok": True, "result": "updated"})
                else:
                    run(
                        """INSERT INTO yingd.selection_watchlist
                           (owner_id, source_type, source_key, item_id, item_url, shop_name, img_url,
                            category_name, current_price, current_sales, last_collected_at, next_check_date, status)
                           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'active')""",
                        (user.owner_id, it.source_type, it.source_key, src.get("item_id"),
                         src.get("item_url"), src.get("shop_name"), src.get("img_url"),
                         src.get("category"), src.get("price"), src.get("sales_num"),
                         src.get("stat_date"), next_check_from()))
                    results.append({"source_key": it.source_key, "ok": True, "result": "inserted"})

            elif action == "unwatch":
                n = run("""UPDATE yingd.selection_watchlist SET status='paused'
                           WHERE owner_id=%s AND source_type=%s AND source_key=%s""",
                        (user.owner_id, it.source_type, it.source_key))
                results.append({"source_key": it.source_key, "ok": True, "result": f"paused:{n}"})

            elif action == "snapshot":
                w = one("""SELECT id FROM yingd.selection_watchlist
                           WHERE owner_id=%s AND source_type=%s AND source_key=%s""",
                        (user.owner_id, it.source_type, it.source_key))
                if not w:
                    raise ValueError("未加入关注夹，无法存快照")
                src = fetch_source_item(it.source_type, it.source_key)
                if not src:
                    raise ValueError("来源商品不存在")
                run(
                    """INSERT INTO yingd.selection_competitor_snapshots
                       (owner_id, watch_id, source_type, source_key, item_id, price, sales_num,
                        pay_buyers, img_url, collected_at)
                       VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                    (user.owner_id, w["id"], it.source_type, it.source_key, src.get("item_id"),
                     src.get("price"), src.get("sales_num"), src.get("pay_buyers"),
                     src.get("img_url"), datetime.now()))
                results.append({"source_key": it.source_key, "ok": True, "result": "snapshot_saved"})

            elif action == "candidate":
                dup = scalar(
                    """SELECT candidate_code FROM yingd.selection_candidates
                       WHERE owner_id=%s AND source_type=%s AND source_key=%s""",
                    (user.owner_id, it.source_type, it.source_key))
                if dup:
                    results.append({"source_key": it.source_key, "ok": True, "result": f"exists:{dup}"})
                    continue
                src = fetch_source_item(it.source_type, it.source_key)
                if not src:
                    raise ValueError("来源商品不存在")
                code = str(uuid.uuid4())
                run(
                    """INSERT INTO yingd.selection_candidates
                       (owner_id, candidate_code, source_type, source_key, item_id, product_name,
                        image_url, highlight, similarity_type, status)
                       VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,'pending')""",
                    (user.owner_id, code, it.source_type, it.source_key, src.get("item_id"),
                     src.get("name"), src.get("img_url"),
                     body.payload.get("highlight", ""), body.payload.get("similarity_type")))
                results.append({"source_key": it.source_key, "ok": True, "result": code})

            elif action == "check_done":
                n = run(
                    """UPDATE yingd.selection_watchlist
                       SET last_collected_at=%s, next_check_date=%s
                       WHERE owner_id=%s AND source_type=%s AND source_key=%s""",
                    (date.today(), next_check_from(), user.owner_id, it.source_type, it.source_key))
                results.append({"source_key": it.source_key, "ok": True, "result": f"checked:{n}"})
        except Exception as exc:
            results.append({"source_key": it.source_key, "ok": False, "error": str(exc)})

    ok_n = sum(1 for r in results if r["ok"])
    log_action(user, "status", "batch", body.action,
               detail={"total": len(results), "ok": ok_n, "failed": len(results) - ok_n})
    return {"action": action, "total": len(results), "ok": ok_n,
            "failed": len(results) - ok_n, "results": results}


@app.post("/api/competitors/{source_type}/{source_key}/watch")
def watch_one(source_type: str, source_key: str, user: User = Depends(current_user)):
    return competitor_batch(BatchBody(items=[BatchItem(source_type=source_type, source_key=unquote(source_key))],
                                      action="watch"), user)


@app.delete("/api/competitors/{source_type}/{source_key}/watch")
def unwatch_one(source_type: str, source_key: str, user: User = Depends(current_user)):
    return competitor_batch(BatchBody(items=[BatchItem(source_type=source_type, source_key=unquote(source_key))],
                                      action="unwatch"), user)


@app.get("/api/competitors/{source_type}/{source_key}/history")
def competitor_history(source_type: str, source_key: str, user: User = Depends(current_user)):
    w = one("""SELECT id, img_url, current_price, current_sales, last_collected_at, next_check_date
               FROM yingd.selection_watchlist
               WHERE owner_id=%s AND source_type=%s AND source_key=%s""",
            (user.owner_id, source_type, unquote(source_key)))
    if not w:
        raise api_error(404, "NOT_WATCHED", "该商品不在你的关注夹，没有历史快照")
    snaps = private(
        """SELECT price, sales_num, pay_buyers, img_url, collected_at
           FROM yingd.selection_competitor_snapshots
           WHERE owner_id=%s AND watch_id=%s ORDER BY collected_at ASC""",
        (user.owner_id, w["id"]),
    )
    return {"watch": row_out(w), "snapshots": [row_out(s) for s in snaps]}


# --------------------------- 候选池 ---------------------------

CANDIDATE_COLS = """candidate_code, source_type, source_key, item_id, style_code, product_name,
                    image_url, highlight, differentiation, similarity_type, is_no_return, status,
                    score_growth, score_sales, score_price, score_similarity, score_competition,
                    potential_score, recommendation, decision_reason, judgement_id, created_at, updated_at"""


@app.get("/api/candidates")
def list_candidates(
    user: User = Depends(current_user),
    page: int = 1,
    page_size: int = 20,
    status: Optional[str] = None,
    keyword: Optional[str] = None,
    min_score: Optional[float] = None,
    sort: str = "score_desc",
    exclude_drop: bool = False,
):
    page, page_size = page_args(page, page_size)
    where, args = ["owner_id = %s"], [user.owner_id]
    if status:
        where.append("status = %s"); args.append(status)
    elif exclude_drop:
        # 默认列表不混「已放弃」，要看就选「已放弃」筛选（2026-12-15 运营反馈）
        where.append("status <> 'drop'")
    if keyword:
        where.append("(product_name LIKE %s OR style_code LIKE %s)")
        args += [f"%{keyword}%"] * 2
    if min_score is not None:
        where.append("COALESCE(potential_score,0) >= %s"); args.append(min_score)
    order = "COALESCE(potential_score,0) DESC, updated_at DESC" if sort == "score_desc" else "updated_at DESC"
    w = " AND ".join(where)
    total = scalar(f"SELECT COUNT(*) AS c FROM yingd.selection_candidates WHERE {w}", args) or 0
    data = private(
        f"""SELECT {CANDIDATE_COLS} FROM yingd.selection_candidates
            WHERE {w} ORDER BY {order} LIMIT %s OFFSET %s""",
        args + [page_size, (page - 1) * page_size],
    )
    out = [row_out(r) for r in data]

    # 运营 2026-12-09：候选池卡片右侧不该让人手填 5 个评分滑块，
    # 要像机会点那样直接看到「我店是否有上架」的三栏对比。
    # 候选池表里没存这些，按当前索引实时算 Top5。
    idx = load_index()
    own_matches_all, jst_matches_all, levels = {}, {}, {}
    if idx is not None and out:
        import numpy as np
        V, keys = idx["vectors"], idx["keys"]
        pm = {(k.get("source_type"), str(k.get("source_key"))): n for n, k in enumerate(keys)}
        own_idx = np.array([n for n, k in enumerate(keys)
                            if k.get("source_type") == "ods"
                            and (not CFG["opportunity"].get("own_shops")
                                 or k.get("shop_name") in CFG["opportunity"]["own_shops"])],
                           dtype=np.int64)
        jst_idx = np.array([n for n, k in enumerate(keys)
                            if k.get("source_type") == "jst"
                            and not str(k.get("style_code") or "").startswith("下架")],
                           dtype=np.int64)
        for r in out:
            n = pm.get((str(r.get("source_type")), str(r.get("source_key"))))
            if n is None:
                continue
            so = zone_scores(V[n:n + 1], V[own_idx], idx).ravel()
            sj = zone_scores(V[n:n + 1], V[jst_idx], idx).ravel()
            # 聚水潭分级池：低质小图默认扣分，清晰池没像的才让它冒头
            try:
                from jst_pool import load_pools
                clear_idx2, fb2 = load_pools(jst_idx, keys)
                if fb2 is not None and len(clear_idx2):
                    clear_pos2 = np.array([np.where(jst_idx == gi)[0][0] for gi in clear_idx2], dtype=np.int64)
                    low_pos2 = np.array([p for p in range(len(jst_idx)) if p not in set(clear_pos2.tolist())],
                                        dtype=np.int64)
                    sj[low_pos2] -= 0.02   # 低质图统一扣分，清晰款优先（与扫描口径一致）
            except Exception:
                pass
            to, tj = np.argsort(-so)[:5], np.argsort(-sj)[:5]
            own_matches_all[r["candidate_code"]] = [
                {"score": round(float(so[int(t)]), 4),
                 "title": keys[int(own_idx[int(t)])].get("item_name"),
                 "img_url": enc_img_url(keys[int(own_idx[int(t)])].get("img_url")),
                 "source_key": keys[int(own_idx[int(t)])].get("source_key")}
                for t in to]
            jst_matches_all[r["candidate_code"]] = [
                {"score": round(float(sj[int(t)]), 4),
                 "style_code": clean_style_code(keys[int(jst_idx[int(t)])].get("style_code")),
                 "img_url": enc_img_url(keys[int(jst_idx[int(t)])].get("img_url"))}
                for t in tj]
            best = float(so.max()) if so.size else 0.0
            thr = float(CFG["opportunity"]["same_threshold"])
            sim = float(CFG["opportunity"]["similar_threshold"])
            levels[r["candidate_code"]] = "same" if best >= thr else ("similar" if best >= sim else "none")
    for r in out:
        r["own_matches"] = own_matches_all.get(r["candidate_code"], [])
        r["jst_matches"] = jst_matches_all.get(r["candidate_code"], [])
        r["own_match_level"] = levels.get(r["candidate_code"], "none")

    return {"items": out, "total": total, "page": page, "page_size": page_size}


class CandidateCreate(Strict):
    source_type: str
    source_key: str
    product_name: Optional[str] = None
    image_url: Optional[str] = None
    # 兼容旧前端字段（2026-12-15 曾经传 title/img_url 被 422）
    title: Optional[str] = None
    img_url: Optional[str] = None
    highlight: str = ""
    differentiation: str = ""
    similarity_type: Optional[str] = None
    is_no_return: bool = False


@app.post("/api/candidates")
def create_candidate(body: CandidateCreate, user: User = Depends(current_user)):
    guard_no_owner_in_body(body.model_dump())
    dup = scalar(
        """SELECT candidate_code FROM yingd.selection_candidates
           WHERE owner_id=%s AND source_type=%s AND source_key=%s""",
        (user.owner_id, body.source_type, body.source_key))
    if dup:
        raise api_error(409, "ALREADY_IN_CANDIDATE", "该商品已在候选池", {"candidate_code": dup})
    src = fetch_source_item(body.source_type, body.source_key) or {}
    body.product_name = body.product_name or body.title
    body.image_url = body.image_url or body.img_url
    code = str(uuid.uuid4())
    run(
        """INSERT INTO yingd.selection_candidates
           (owner_id, candidate_code, source_type, source_key, item_id, product_name, image_url,
            highlight, differentiation, similarity_type, is_no_return, status)
           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'pending')""",
        (user.owner_id, code, body.source_type, body.source_key, src.get("item_id"),
         body.product_name or src.get("name"), body.image_url or src.get("img_url"),
         body.highlight, body.differentiation, body.similarity_type,
         1 if body.is_no_return else 0),
    )
    log_action(user, "import", "candidate", code, detail={"source": body.source_type})
    return {"ok": True, "candidate_code": code}


class CandidatePatch(Strict):
    highlight: Optional[str] = None
    differentiation: Optional[str] = None
    similarity_type: Optional[str] = None
    is_no_return: Optional[bool] = None
    status: Optional[str] = None
    decision_reason: Optional[str] = None
    score_growth: Optional[int] = None
    score_sales: Optional[int] = None
    score_price: Optional[int] = None
    score_similarity: Optional[int] = None
    score_competition: Optional[int] = None


ALLOWED_TRANSITIONS = {
    "pending": {"follow", "drop"},
    "follow": {"launched", "drop"},
    "drop": {"pending"},
    "launched": set(),
}


def get_candidate_or_404(user: User, code: str) -> dict:
    c = one("""SELECT * FROM yingd.selection_candidates
               WHERE owner_id=%s AND candidate_code=%s""", (user.owner_id, code))
    if not c:
        raise api_error(404, "CANDIDATE_NOT_FOUND", "候选不存在")
    return c


def has_same_item_judgement(user: User, cand: dict) -> bool:
    return bool(scalar(
        """SELECT COUNT(*) AS c FROM yingd.selection_similarity_judgements
           WHERE owner_id=%s
             AND conclusion IN ('同款','同款（同商品不同主图）','高度相似')
             AND ((base_source_type=%s AND base_source_key=%s) OR (target_source_type=%s AND target_source_key=%s))""",
        (user.owner_id, cand["source_type"], cand["source_key"], cand["source_type"], cand["source_key"]),
    ))


def _norm_title(t) -> str:
    """标题归一化：去掉空白、转小写。跨天匹配以它为准。"""
    return re.sub(r"\s+", "", str(t or "")).lower()


def market_identity_key(source_type, shop_name, title) -> str:
    """市场款稳定身份键：source_type + 店名 + 归一化标题。

    为什么不用 source_key：生意参谋每次抓取的 item_id 是加密串、每期会变，
    昨天的人工判定/「老面孔」识别套到今天的新 id 上会失效（2026-12-16 踩过）。
    身份键同时用于：人工判定绑定、新上榜跨期比对。
    """
    raw = f"{source_type or ''}|{shop_name or ''}|{_norm_title(title)}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:40]


def match_opp_verdict(verdicts: dict, source_type, source_key, shop_name, title, own_key=None):
    """按稳定身份键找人工判定，找不到再退回旧 (source_type, source_key)。

    判定记录里带了 own_source_key（判定时绑定的我店候选）——
    如果现在 Top1 候选变了，这条判定已不适用，返回 None 让它自动失效。
    """
    rec = None
    try:
        rec = verdicts.get(("id", market_identity_key(source_type, shop_name, title)))
    except Exception:
        rec = None
    if rec is None:
        rec = verdicts.get(("raw", source_type, str(source_key)))
    if rec is None:
        return None
    if rec.get("own_source_key") and own_key and str(rec["own_source_key"]) != str(own_key):
        return None
    return rec


def load_opp_verdicts(user: User) -> dict:
    """人工判定表 -> 两种键都能查：
       ("id", 稳定身份键) / ("raw", source_type, source_key) -> 判定记录 dict。

    记录里带 verdict / model_version（判定时的模型版本）/ own_source_key（绑定的我店候选）/
    judged_score（判定时的分数）。旧判定跨模型继续生效，但页面据 model_version 标「旧口径判定」。
    """
    try:
        data = rows("""SELECT source_type, source_key, identity_key, verdict, model_version,
                              own_source_key, judged_score
                       FROM yingd.selection_opportunity_verdicts
                       WHERE owner_id=%s ORDER BY id ASC""",
                    (user.owner_id,))
    except Exception:
        return {}
    out = {}
    for d in data:
        verdict = d.get("verdict")
        if verdict not in ("same", "diff", "similar"):
            continue
        rec = {"verdict": verdict, "model_version": d.get("model_version"),
               "own_source_key": d.get("own_source_key"), "judged_score": d.get("judged_score")}
        if d.get("identity_key"):
            out[("id", str(d["identity_key"]))] = rec
        out[("raw", d["source_type"], str(d["source_key"]))] = rec
    return out


def effective_thresholds() -> dict:
    """当前实际生效的阈值（页面说明/徽标只认这个，避免和配置里多套阈值漂移）。"""
    oc = CFG.get("opportunity") or {}
    same = float(oc.get("dinov3_same_threshold", 0.78)) if IS_DINOV3 else float(oc.get("same_threshold", 0.78))
    return {
        "same": same,
        "high": float(oc.get("high_similar_threshold", 0.65)),
        "similar": float(oc.get("similar_threshold", 0.50)),
        "jst_min": float(oc.get("jst_min", 0.68)),
    }


def compute_score(scores: dict) -> tuple[float, str]:
    w = CFG["scoring"]["weights"]
    total_w = sum(float(v) for v in w.values()) or 1.0
    got = 0.0
    for k in ("growth", "sales", "price", "similarity", "competition"):
        v = scores.get(f"score_{k}")
        got += (float(v) if v else 0.0) * float(w.get(k, 0))
    val = round(got / total_w, 2)
    th = CFG["scoring"]["recommend"]
    if val >= float(th.get("follow", 3.6)):
        rec = "follow"
    elif val >= float(th.get("watch", 2.6)):
        rec = "watch"
    else:
        rec = "avoid"
    return val, rec


@app.patch("/api/candidates/{candidate_code}")
def patch_candidate(candidate_code: str, body: CandidatePatch, user: User = Depends(current_user)):
    payload = body.model_dump(exclude_none=True)
    guard_no_owner_in_body(payload)
    cand = get_candidate_or_404(user, candidate_code)

    if "status" in payload and payload["status"] != cand["status"]:
        target = payload["status"]
        if target not in ALLOWED_TRANSITIONS.get(cand["status"], set()):
            raise api_error(422, "BAD_TRANSITION", f"不允许从 {cand['status']} 流转到 {target}")
        if target == "follow":
            missing = []
            if not (payload.get("highlight", cand.get("highlight")) or "").strip():
                missing.append("highlight")
            if not (payload.get("differentiation", cand.get("differentiation")) or "").strip():
                missing.append("differentiation")
            if missing:
                raise api_error(422, "DIFFERENTIATION_REQUIRED",
                                "转为跟款前必须填写我的亮点和差异化点", {"missing": missing})
            if CFG["scoring"].get("require_judgement_for_follow") and not has_same_item_judgement(user, cand):
                raise api_error(422, "JUDGEMENT_REQUIRED",
                                "转为跟款前至少需要一条同款或高度相似的判定记录",
                                {"candidate_code": candidate_code})

    sets, args = [], []
    for k in ("highlight", "differentiation", "similarity_type", "decision_reason",
              "score_growth", "score_sales", "score_price", "score_similarity", "score_competition"):
        if k in payload:
            if k.startswith("score_") and not (1 <= int(payload[k]) <= 5):
                raise api_error(400, "BAD_SCORE", f"{k} 必须在 1–5 之间")
            sets.append(f"{k}=%s"); args.append(payload[k])
    if "is_no_return" in payload:
        sets.append("is_no_return=%s"); args.append(1 if payload["is_no_return"] else 0)
    if "status" in payload:
        sets.append("status=%s"); args.append(payload["status"])

    if sets:
        args += [user.owner_id, candidate_code]
        run(f"UPDATE yingd.selection_candidates SET {', '.join(sets)} WHERE owner_id=%s AND candidate_code=%s", args)
        if "status" in payload:
            log_action(user, "status", "candidate", candidate_code,
                       from_value=cand["status"], to_value=payload["status"])
    return {"ok": True, "candidate": row_out(get_candidate_or_404(user, candidate_code))}


@app.get("/api/candidates/export")
def export_candidates(user: User = Depends(current_user), status: Optional[str] = None):
    where, args = ["owner_id=%s"], [user.owner_id]
    if status:
        where.append("status=%s"); args.append(status)
    data = private(
        f"""SELECT {CANDIDATE_COLS} FROM yingd.selection_candidates
            WHERE {' AND '.join(where)} ORDER BY COALESCE(potential_score,0) DESC""",
        args,
    )
    return csv_response(
        f"candidates_{date.today():%Y%m%d}.csv",
        ["候选ID", "来源", "来源键", "款号", "商品名", "亮点", "差异化点", "状态",
         "涨速", "销量", "价格带", "相似度", "竞争度", "潜力分", "建议"],
        [[r["candidate_code"], r["source_type"], r["source_key"], r["style_code"], r["product_name"],
          r["highlight"], r["differentiation"], r["status"], r["score_growth"], r["score_sales"],
          r["score_price"], r["score_similarity"], r["score_competition"],
          float(r["potential_score"]) if r["potential_score"] is not None else "",
          r["recommendation"]] for r in data],
    )


@app.get("/api/candidates/{candidate_code}")
def candidate_detail(candidate_code: str, user: User = Depends(current_user)):
    cand = get_candidate_or_404(user, candidate_code)
    judged = private(
        """SELECT id, base_source_type, base_source_key, target_source_type, target_source_key,
                  score_whole, score_body, score_cup, score_fused, conclusion, confidence,
                  key_difference, reason, judged_by, created_at
           FROM yingd.selection_similarity_judgements
           WHERE owner_id=%s
             AND ((base_source_type=%s AND base_source_key=%s) OR (target_source_type=%s AND target_source_key=%s))
           ORDER BY created_at DESC LIMIT 20""",
        (user.owner_id, cand["source_type"], cand["source_key"], cand["source_type"], cand["source_key"]),
    )
    return {"candidate": row_out(cand), "judgements": [row_out(j) for j in judged]}


@app.post("/api/candidates/{candidate_code}/score")
def score_candidate(candidate_code: str, body: CandidatePatch, user: User = Depends(current_user)):
    cand = get_candidate_or_404(user, candidate_code)
    merged = {f"score_{k}": getattr(body, f"score_{k}", None) or cand.get(f"score_{k}")
              for k in ("growth", "sales", "price", "similarity", "competition")}
    if all(v is None for v in merged.values()):
        raise api_error(422, "NO_SCORE", "请至少填写一项评分")
    val, rec = compute_score(merged)
    run("""UPDATE yingd.selection_candidates
           SET score_growth=%s, score_sales=%s, score_price=%s, score_similarity=%s,
               score_competition=%s, potential_score=%s, recommendation=%s
           WHERE owner_id=%s AND candidate_code=%s""",
        (merged["score_growth"], merged["score_sales"], merged["score_price"],
         merged["score_similarity"], merged["score_competition"], val, rec,
         user.owner_id, candidate_code))
    log_action(user, "score", "candidate", candidate_code, to_value=str(val))
    return {
        "candidate_code": candidate_code,
        "potential_score": val,
        "recommendation": rec,
        "weights": CFG["scoring"]["weights"],
        "thresholds": CFG["scoring"]["recommend"],
        "disclaimer": "潜力分是辅助判断，不替代人工决策",
    }


# --------------------------- 以图搜同款 ---------------------------

_INDEX_CACHE: dict = {"mtime": None, "idx": None}


def load_index():
    """读取本地向量索引；不存在时返回 None，由调用方给 503，不返回假分数。

    按文件 mtime 缓存：分区编码后 vectors.npy 约 117MB，每次请求都重新 np.load
    要 1 秒多。用 mtime 做失效判断，重建索引后不用重启服务也能自动切到新版本。
    """
    vec_path = os.path.join(INDEX_DIR, "vectors.npy")
    meta_path = os.path.join(INDEX_DIR, "meta.json")
    keys_path = os.path.join(INDEX_DIR, "keys.json")
    if not all(os.path.exists(p) for p in (vec_path, meta_path, keys_path)):
        return None
    tex_path = os.path.join(INDEX_DIR, "texture.npy")
    tex_meta_path = os.path.join(INDEX_DIR, "texture.meta.json")
    ptype_path = os.path.join(INDEX_DIR, "photo_type.npy")
    try:
        mtime = (os.path.getmtime(vec_path), os.path.getmtime(meta_path),
                 os.path.getmtime(keys_path),
                 os.path.getmtime(tex_path) if os.path.exists(tex_path) else 0,
                 os.path.getmtime(ptype_path) if os.path.exists(ptype_path) else 0,
                 os.path.getmtime(os.path.join(INDEX_DIR, "color.npy"))
                 if os.path.exists(os.path.join(INDEX_DIR, "color.npy")) else 0)
    except OSError:
        return None
    if _INDEX_CACHE["idx"] is not None and _INDEX_CACHE["mtime"] == mtime:
        return _INDEX_CACHE["idx"]

    import numpy as np

    vecs = np.load(vec_path).astype("float32")
    with open(keys_path, "r", encoding="utf-8") as f:
        keys = json.load(f)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    # 纹理索引（LBP 直方图）与 keys.json 同序；缺失或行数对不上就不启用融合
    tex = None
    tex_meta = None
    if os.path.exists(tex_path) and os.path.exists(tex_meta_path):
        try:
            t = np.load(tex_path).astype("float32")
            with open(tex_meta_path, "r", encoding="utf-8") as f:
                tm = json.load(f)
            if t.shape[0] == len(keys):
                tex, tex_meta = t, tm
            else:
                print(f"[warn] 纹理索引行数 {t.shape[0]} 与 keys {len(keys)} 不一致，本次不启用纹理融合")
        except Exception as e:
            print(f"[warn] 纹理索引读取失败，退回纯结构分：{e}")

    # 拍摄方式（0=平铺/白底，1=模特上身，-1=未识别）。
    # 对应运营清单里的「拍摄角度」干扰项：两侧类型不同时分数天然偏低，要在页面上标出来，
    # 不然运营会把它当成算法判错。
    ptype = None
    if os.path.exists(ptype_path):
        try:
            p = np.load(ptype_path)
            if p.shape[0] == len(keys):
                ptype = p
        except Exception:
            pass

    # 颜色索引（HSV 直方图）：用于「结构不够高时颜色必须对得上」的条件否决
    color = None
    color_path = os.path.join(INDEX_DIR, "color.npy")
    if os.path.exists(color_path):
        try:
            cc = np.load(color_path).astype("float32")
            if cc.shape[0] == len(keys):
                color = cc
        except Exception:
            pass

    idx = {"vectors": vecs, "keys": keys, "meta": meta, "texture": tex, "tex_meta": tex_meta,
           "photo_type": ptype, "color": color}
    _INDEX_CACHE.update({"mtime": mtime, "idx": idx})
    return idx


PHOTO_LABEL = {1: "模特上身", 0: "平铺/白底", -1: "未知"}


def index_zones(idx) -> tuple[int, int]:
    """返回 (分区数, 每区维度)。旧索引没有这两个字段，按单区处理。"""
    meta = (idx or {}).get("meta") or {}
    vecs = idx["vectors"]
    nz = int(meta.get("zone_count") or 1)
    zd = int(meta.get("zone_dim") or vecs.shape[1])
    if nz * zd != vecs.shape[1]:      # meta 与文件不一致时按单区兜底，不静默算错
        return 1, int(vecs.shape[1])
    return nz, zd


def zone_scores(Q, D, idx):
    """Q (m, dim) × D (n, dim) → (m, n)。

    当前索引（DINOv2 整图 768 维）是单区，走 Q @ D.T 快路径。
    只有多区索引（CLIP 四区那种 2048 维）才需要按区分段算再取均值 ——
    那时直接点积得到的是四个区点积的**和**（约 4 倍），阈值要跟着放大四倍。

    单条向量请先 reshape(1, -1)。
    """
    import numpy as np

    Q = np.asarray(Q, dtype="float32")
    D = np.asarray(D, dtype="float32")
    if Q.ndim == 1:
        Q = Q.reshape(1, -1)
    if D.ndim == 1:
        D = D.reshape(1, -1)
    nz, zd = index_zones(idx)
    if nz <= 1:
        return Q @ D.T
    out = None
    for k in range(nz):
        part = Q[:, k * zd:(k + 1) * zd] @ D[:, k * zd:(k + 1) * zd].T
        out = part if out is None else out + part
    return out / nz


def tex_hist_scores(Qh, Dh, chunk: int = 256):
    """LBP 直方图交集相似度。Qh (m,32), Dh (n,32) → (m,n)。

    用直方图交集（sum of min）而不是余弦：直方图是非负且和为 1 的分布，
    交集对「谁多谁少」的差异更敏感，实测比余弦稳。
    分块算避免 m×n×32 的中间数组撑爆内存。
    """
    import numpy as np

    out = np.empty((Qh.shape[0], Dh.shape[0]), dtype="float32")
    for i in range(0, Qh.shape[0], chunk):
        blk = Qh[i:i + chunk]
        out[i:i + chunk] = np.minimum(blk[:, None, :], Dh[None, :, :]).sum(axis=2)
    return out


def color_scores(Qh, Dh, chunk: int = 256):
    """HSV 直方图交集。Qh (m,192), Dh (n,192) → (m,n)

    当前**不参与判定** —— DINO 的 AUC 0.976 已不需要颜色兜底，
    且 color.npy 还是 14,342 行（索引已 16,005），行数对不上。
    重建 color.npy 后可把这个函数接回判定链路。
    """
    import numpy as np

    out = np.empty((Qh.shape[0], Dh.shape[0]), dtype="float32")
    for i in range(0, Qh.shape[0], chunk):
        blk = Qh[i:i + chunk]
        out[i:i + chunk] = np.minimum(blk[:, None, :], Dh[None, :, :]).sum(axis=2)
    return out


def blend_scores(S_clip, idx, qi=None, di=None, wc=None, wt=None):
    """结构分 + 纹理分融合。

    运营 2026-12-07 给的清单里「面料与纹理」是款式本体特征，但四区 CLIP 把它揉进罩杯区、
    没有独立维度。实测（calibration/fusion_probe.json，21 对）：
        纯结构分   同款 min 0.9383 / 不同款 max 0.9608 → 重叠（俞兆林那条 0.9608 误判）
        结构 0.4 : 纹理 0.6 → 同款 min 0.9398 / 不同款 max 0.8759，间隔 +0.0639，AUC 1.0
    所以按 0.4 / 0.6 融合。缺纹理的那条（下载失败或旧索引）自动退回纯结构分。

    qi / di 是 Q、D 在索引里的行号；不传则视为全部。
    """
    import numpy as np

    tex = idx.get("texture")
    if tex is None:
        return S_clip
    # 配置里已去掉 blend_clip/blend_tex；只有重建了纹理索引才会走到融合分支
    # 2026-12-14：wc/wt 允许调用方显式传（只有「市场款 vs 聚水潭」那条线传 0.4/0.6，
    # 其他调用方不传 -> 仍按 CFG 的 1.0/0.0，即纯结构分，不受影响）
    if wc is None:
        wc = float(CFG["opportunity"].get("blend_clip") or 1.0)
    if wt is None:
        wt = float(CFG["opportunity"].get("blend_tex") or 0.0)
    if wc + wt <= 0 or wt <= 0:
        # 没开纹理（wt=0）直接返回，连 S_tex 都不算：既保持行为完全一致，
        # 也避免给 S_mm / S_own 这些不走纹理的路径白算 4M 对直方图交集。
        return S_clip
    Qh = tex if qi is None else tex[qi]
    Dh = tex if di is None else tex[di]
    S_tex = tex_hist_scores(Qh, Dh)
    # 零向量 = 这张图没算出纹理，该条用纯结构分，不能被 0 拉低
    ok_q = (np.abs(Qh).sum(axis=1) > 0)
    ok_d = (np.abs(Dh).sum(axis=1) > 0)
    mask = ok_q[:, None] & ok_d[None, :]
    blend = (wc / (wc + wt)) * S_clip + (wt / (wc + wt)) * S_tex
    return np.where(mask, blend, S_clip)


class SearchQuery(Strict):
    source_type: str
    source_key: str


class SearchBody(Strict):
    query: SearchQuery
    top_k: int = 50
    min_score: Optional[float] = None
    filters: dict = Field(default_factory=dict)


@app.post("/api/similarity/search")
def similarity_search(body: SearchBody, user: User = Depends(current_user)):
    guard_no_owner_in_body(body.model_dump())
    idx = load_index()
    if idx is None:
        raise api_error(503, "INDEX_NOT_READY",
                        "以图搜款索引尚未构建。请先运行 build_index.py 建库，接口不会返回伪造分数。")
    import numpy as np

    src = fetch_source_item(body.query.source_type, body.query.source_key)
    if not src or not src.get("img_url"):
        raise api_error(404, "QUERY_IMAGE_MISSING", "查询商品或主图不存在")

    t0 = time.time()
    key_map = {(k["source_type"], k["source_key"]): i for i, k in enumerate(idx["keys"])}
    pos = key_map.get((body.query.source_type, body.query.source_key))
    if pos is None:
        raise api_error(409, "NOT_IN_INDEX", "该商品不在当前索引版本中，请先重建索引")

    q = idx["vectors"][pos]
    allpos = np.arange(len(keys), dtype=np.int64)
    sims = blend_scores(
        zone_scores(idx["vectors"], q.reshape(1, -1), idx),
        idx, allpos, np.array([pos], dtype=np.int64)).ravel()
    top_k = min(int(body.top_k or CFG["similarity"]["top_k"]), 200)
    order = np.argsort(-sims)[: top_k + 1]
    min_score = float(body.min_score if body.min_score is not None else CFG["similarity"]["min_score"])

    allow = set(body.filters.get("source_types") or [])
    items = []
    for rank, i in enumerate(order):
        k = idx["keys"][int(i)]
        if (k["source_type"], k["source_key"]) == (body.query.source_type, body.query.source_key):
            continue
        score = float(sims[int(i)])
        if score < min_score:
            continue
        if allow and k["source_type"] not in allow:
            continue
        items.append({
            "rank": len(items) + 1,
            "source_type": k["source_type"],
            "source_key": k["source_key"],
            "style_code": k.get("style_code"),
            "shop_name": k.get("shop_name"),
            "image_url": k.get("img_url"),
            "score_whole": round(score, 4),
            "score_body": None,
            "score_cup": None,
            "score_fused": round(score, 4),
            "view_hits": 1,
            "is_exact": score >= 0.9999,
        })
        if len(items) >= top_k:
            break

    return {
        "query_source": body.query.model_dump(),
        "took_ms": int((time.time() - t0) * 1000),
        "index_version": idx["meta"].get("version", CFG["similarity"]["index_version"]),
        "items": items,
        "note": "相似分只用于排序，不直接作为同款结论",
    }


DIMENSIONS = ["杯型", "钢圈", "背型", "肩带走向", "花纹工艺"]
DECISIVE = ["杯型", "钢圈", "背型"]


class JudgeBody(Strict):
    base: SearchQuery
    target: SearchQuery
    judge_mode: str = "manual"


@app.post("/api/similarity/judge")
def similarity_judge(body: JudgeBody, user: User = Depends(current_user)):
    if body.judge_mode == "ai":
        raise api_error(503, "MODEL_NOT_CONFIGURED",
                        "未配置视觉判定模型。人工逐维判定可用 /api/similarity/judge/manual，系统不会伪造 AI 结论。")
    b = fetch_source_item(body.base.source_type, body.base.source_key)
    t = fetch_source_item(body.target.source_type, body.target.source_key)
    if not b or not t:
        raise api_error(404, "ITEM_NOT_FOUND", "基准或对比商品不存在")
    return {
        "judge_mode": "manual",
        "base": {"source_type": body.base.source_type, "source_key": body.base.source_key,
                 "image_url": b.get("img_url"), "name": b.get("name")},
        "target": {"source_type": body.target.source_type, "source_key": body.target.source_key,
                   "image_url": t.get("img_url"), "name": t.get("name")},
        "dimensions": [{"dimension": d, "options": ["一致", "不一致", "看不清"], "decisive": d in DECISIVE}
                       for d in DIMENSIONS],
        "conclusions": ["同款", "同款（同商品不同主图）", "高度相似", "部分相似", "不相似", "无法判断"],
        "rules": {
            "五个维度必须齐全": True,
            "决定性维度不一致不得判同款": True,
            "信息不足只能判无法判断或高度相似": True,
        },
    }


class DimResult(Strict):
    dimension: str
    result: str
    evidence: Optional[str] = None


class ManualJudgeBody(Strict):
    base: SearchQuery
    target: SearchQuery
    dimensions: list[DimResult]
    conclusion: str
    confidence: int = 0
    key_difference: Optional[str] = None
    reason: Optional[str] = None


@app.post("/api/similarity/judge/manual")
def similarity_judge_manual(body: ManualJudgeBody, user: User = Depends(current_user)):
    guard_no_owner_in_body(body.model_dump())
    got = {d.dimension for d in body.dimensions}
    missing = [d for d in DIMENSIONS if d not in got]
    if missing:
        raise api_error(422, "DIMENSIONS_INCOMPLETE", "五个维度必须齐全", {"missing": missing})

    bad = [d.dimension for d in body.dimensions
           if d.dimension in DECISIVE and d.result == "不一致"]
    if bad and body.conclusion in ("同款", "同款（同商品不同主图）"):
        raise api_error(422, "DECISIVE_MISMATCH",
                        "决定性维度不一致时不能判为同款", {"dimensions": bad})

    if any(d.result == "看不清" for d in body.dimensions) and \
            body.conclusion in ("同款", "同款（同商品不同主图）"):
        raise api_error(422, "INSUFFICIENT_INFO",
                        "存在看不清的维度时只能判无法判断或高度相似")

    b = fetch_source_item(body.base.source_type, body.base.source_key)
    t = fetch_source_item(body.target.source_type, body.target.source_key)
    if not b or not t:
        raise api_error(404, "ITEM_NOT_FOUND", "基准或对比商品不存在")

    prev = one(
        """SELECT id FROM yingd.selection_similarity_judgements
           WHERE owner_id=%s AND base_source_type=%s AND base_source_key=%s
             AND target_source_type=%s AND target_source_key=%s
           ORDER BY id DESC LIMIT 1""",
        (user.owner_id, body.base.source_type, body.base.source_key,
         body.target.source_type, body.target.source_key),
    )
    dims = [d.model_dump() for d in body.dimensions]
    if prev:
        run(
            """UPDATE yingd.selection_similarity_judgements
               SET conclusion=%s, confidence=%s, dimensions_json=%s, key_difference=%s,
                   reason=%s, judged_by='manual', updated_at=NOW()
               WHERE owner_id=%s AND id=%s""",
            (body.conclusion, body.confidence, json.dumps(dims, ensure_ascii=False),
             body.key_difference, body.reason, user.owner_id, prev["id"]),
        )
        jid = prev["id"]
    else:
        with tx() as c, c.cursor() as cur:
            cur.execute(
                """INSERT INTO yingd.selection_similarity_judgements
                   (owner_id, base_source_type, base_source_key, base_item_id, base_img_url,
                    target_source_type, target_source_key, target_item_id, target_img_url,
                    conclusion, confidence, dimensions_json, key_difference, reason,
                    judged_by, model_name, prompt_version)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'manual',%s,'v1')""",
                (user.owner_id, body.base.source_type, body.base.source_key, b.get("item_id"),
                 b.get("img_url") or "", body.target.source_type, body.target.source_key,
                 t.get("item_id"), t.get("img_url") or "", body.conclusion, body.confidence,
                 json.dumps(dims, ensure_ascii=False), body.key_difference, body.reason,
                 CFG["similarity"]["model_name"]),
            )
            jid = cur.lastrowid

    log_action(user, "status", "judgement", str(jid), to_value=body.conclusion)
    return {"ok": True, "judgement_id": jid, "conclusion": body.conclusion}


@app.get("/api/similarity/judgements")
def list_judgements(
    user: User = Depends(current_user),
    page: int = 1,
    page_size: int = 20,
    conclusion: Optional[str] = None,
):
    page, page_size = page_args(page, page_size)
    where, args = ["owner_id=%s"], [user.owner_id]
    if conclusion:
        where.append("conclusion=%s"); args.append(conclusion)
    w = " AND ".join(where)
    total = scalar(f"SELECT COUNT(*) AS c FROM yingd.selection_similarity_judgements WHERE {w}", args) or 0
    data = private(
        f"""SELECT id, base_source_type, base_source_key, base_img_url, target_source_type,
                   target_source_key, target_img_url, score_whole, score_body, score_cup,
                   score_fused, conclusion, confidence, key_difference, reason, judged_by, created_at
            FROM yingd.selection_similarity_judgements
            WHERE {w} ORDER BY id DESC LIMIT %s OFFSET %s""",
        args + [page_size, (page - 1) * page_size],
    )
    return {"items": [row_out(r) for r in data], "total": total, "page": page, "page_size": page_size}


@app.get("/api/similarity/judgements/{jid}")
def judgement_detail(jid: int, user: User = Depends(current_user)):
    r = one("""SELECT * FROM yingd.selection_similarity_judgements WHERE owner_id=%s AND id=%s""",
            (user.owner_id, jid))
    if not r:
        raise api_error(404, "JUDGEMENT_NOT_FOUND", "判定记录不存在")
    out = row_out(r)
    if isinstance(out.get("dimensions_json"), str):
        try:
            out["dimensions_json"] = json.loads(out["dimensions_json"])
        except Exception:
            pass
    return out


# --------------------------- 机会点识别 ---------------------------
#
# 三层漏斗：
#   第 0 层 市场池（生意参谋榜单 ∪ 竞店爆款(高销量) ∪ 竞店新品(tb_jingdian_xinpin)，按 item_id 去重）
#   第 1 层 对自己店已上架商品（ODS）求最高相似分 —— 判断我们有没有
#   第 2 层 对聚水潭在售可做款求 TopN    —— 判断我们能不能做
#
# 四档结论（2026-12-11 重构：运营指出原三档把"高度相似"和"完全空白"混在一个
# "可跟款"里，873条里799条其实我店有相似款，没有决策参考价值）：
#   already_covered  same       >=0.94  我店已有同款，不用做
#   high_similar     similar    .85-.94 我店有很像的 —— 先人工比对再决定是否跟
#   weak_similar     similar    .80-.85 我店有沾边的 —— 弱参考
#   blank            none       <0.80   我店完全空白 —— 可以放心跟
# 每档内仍保留聚水潭可做款信息（jst_best_score），前端标注"聚水潭有货/无货"。
#
# 分数只用于排序与分档，不直接写成"同款"。索引缺失时整个接口返回 503，
# 绝不返回编造的分数。

OPP_COLS = """id, run_id, market_source_type, market_source_key, market_item_id, market_item_url,
              market_shop_name, market_title, market_img_url, market_price, market_sales,
              market_rank_no, hot_reason, own_best_source_key, own_best_item_id,
              own_best_title, own_best_img_url, own_best_score, match_level, covered_by,
              own_top_json, own_near_n, own_title_score, own_title_flag, own_title_json,
              jst_best_style_code, jst_best_img_url, jst_best_score, jst_top_json,
              market_est_list_date, market_data_date, market_new_tier, market_sales_raw, market_pay_buyers,
              own_dino_score, own_radio_score, same_prob, same_source,
              opportunity_type, priority_score, status, note, created_at"""

TYPE_NAME = {
    "already_covered": "同款·已有",
    "high_similar": "高度相似·先比对",
    "weak_similar": "弱相似·可参考",
    "blank": "完全空白·可跟",
    # 旧档位保留兼容（历史批次/导出仍可能读到）
    "blank_can_follow": "空白·可跟款(旧)",
    "blank_need_develop": "空白·需开发(旧)",
}


def pick_market_hot(rank_top: int, sales_min: int) -> list[dict]:
    """取市场池：生意参谋榜 + 竞店爆款(高销量) + 竞店新品(tb_jingdian_xinpin)，按 item_id 合并去重。"""
    bra = bra_like()
    hot: dict[str, dict] = {}

    # 生意参谋：只看「这次新上榜」的款 —— 2026-12-16 运营口径（已确认：相对上一期，不是历史从未出现）。
    # 最新快照里、上一份快照没有的才留；上次也有、这次还在榜上的老面孔全部剔除。
    # 注意：item_id 每次抓取都会变（跨日匹配不上），所以跨日比对用 店名+标题。
    rank_rows = rows(
        """SELECT c.item_id, c.shop_name, c.item_title, c.img_url, c.item_url, c.rank_no, c.stat_date
           FROM yingd.sc_market_rank c
           WHERE c.category_name LIKE %s AND c.rank_no <= %s
             AND c.stat_date = (SELECT MAX(stat_date) FROM yingd.sc_market_rank)
             AND NOT EXISTS (
               SELECT 1 FROM yingd.sc_market_rank p
               WHERE p.stat_date = (SELECT MAX(stat_date) FROM yingd.sc_market_rank
                                    WHERE stat_date < c.stat_date)
                 AND p.shop_name = c.shop_name
                 AND TRIM(p.item_title) = TRIM(c.item_title)
             )
           ORDER BY c.rank_no ASC""", (bra, rank_top))
    for r in rank_rows:
        k = str(r["item_id"])
        hot[k] = {
            "source_type": "rank", "source_key": k, "item_id": k,
            "shop_name": r["shop_name"], "title": r["item_title"], "img_url": r["img_url"],
            "item_url": r.get("item_url"),
            "price": None, "sales": None, "rank_no": r["rank_no"],
            "hot_reason": "rank_top", "collected_at": r["stat_date"],
        }

    # 2026-12-11 运营要求：市场竞店(tb_comp_shop_goods)先不调用，
    # 市场池只保留「生意参谋排行」+「竞店新品(tb_jingdian_xinpin)」两个来源。
    # 原 comp 高销量分支已移除；数据仍在库里，随时可恢复。

    # 竞店新品：tb_jingdian_xinpin（近期上架的竞店在售新款）。
    # 与竞店爆款区别：爆款=历史高销量(tb_comp_shop_goods)，新品=按上架时间分层卡门槛。
    #
    # 运营口径（2026-12-10 定）：
    #   上架 ≤30 天：按近 1 个月付款人数，>=200 才进对标看板做图片对比
    #   上架 31-60 天：按近 2 个月付款人数，>=600 才进对标看板
    #   >60 天不算新品；销量=0 排除；估不出上架日的排除
    # 数据源里只有累计付款人数 sales_num（页面原文 "XX人付款"），因为这些款上架
    # 才 30/60 天内，累计 ≈ 期间付款人数，直接用 sales_num 与门槛比较。
    # 门槛值放在 config.opportunity.new_30d_min / new_60d_min，可维护。
    # 注意：oc（运行时覆盖配置）在调用方 scan_opportunities 里，没传进本函数，
    # 这里直接读 DEFAULT_CONFIG/CFG 合并后的 opportunity 配置。
    _oconf = CFG.get("opportunity") or {}
    n15 = int(_oconf.get("new_15d_min", 100))
    n30 = int(_oconf.get("new_30d_min", 200))
    n60 = int(_oconf.get("new_60d_min", 600))
    new_rows = rows(
        """SELECT item_id, shop_name, item_title, img_url, item_url, price, sales_num, sales_raw,
                  stat_date, est_list_date, DATEDIFF(CURDATE(), est_list_date) AS age_days
           FROM (
             SELECT n.*, ROW_NUMBER() OVER (PARTITION BY item_id ORDER BY stat_date DESC) rn
             FROM yingd.tb_jingdian_xinpin n
             WHERE n.keyword LIKE %s AND n.est_list_date IS NOT NULL
           ) x WHERE rn = 1
           ORDER BY sales_num DESC""", (bra,))
    new_kept = new_dropped = 0
    for r in new_rows:
        k = str(r["item_id"])
        if k in hot:
            continue   # 已被榜单/爆款占用，不重复
        age = r["age_days"]
        pay = int(r["sales_num"] or 0)
        # 分层门槛：≤15天看100（2026-12-17 加），≤30天看200，31-60天看600，>60天不要，销量0不要
        if age is None or age < 0 or pay <= 0:
            new_dropped += 1
            continue
        if age <= 15:
            tier, need = "新品≤15天", n15
        elif age <= 30:
            tier, need = "新品≤30天", n30
        elif age <= 60:
            tier, need = "新品31-60天", n60
        else:
            new_dropped += 1
            continue
        if pay < need:
            new_dropped += 1
            continue
        new_kept += 1
        hot[k] = {
            "source_type": "search", "source_key": k, "item_id": k,
            "shop_name": r["shop_name"], "title": r["item_title"], "img_url": r["img_url"],
            "item_url": r.get("item_url"),
            "price": float(r["price"]) if r["price"] is not None else None,
            "sales": pay, "rank_no": None,
            "hot_reason": "shop_new", "collected_at": r["stat_date"],
            "est_list_date": r.get("est_list_date"),
            "new_tier": tier, "new_age_days": int(age), "pay_buyers": pay,
            "sales_raw": r.get("sales_raw"),
        }
    print(f"      竞店新品分层：纳入 {new_kept}，按门槛排除 {new_dropped}")
    return list(hot.values())


def hot_score(r: dict, rank_top: int, sales_min: int) -> float:
    """市场热度归一化到 0-1：排名越靠前越高，销量越大越高，缺一项就用另一项。"""
    parts = []
    if r.get("rank_no"):
        parts.append(max(0.0, 1.0 - (int(r["rank_no"]) - 1) / max(1, rank_top)))
    if r.get("sales"):
        # 以 20 万作为饱和点，取对数避免头部封顶值拉开过大
        parts.append(min(1.0, math.log10(max(1, int(r["sales"]))) / math.log10(200000)))
    return round(sum(parts) / len(parts), 4) if parts else 0.0


_POOL_CACHE = {"at": 0.0, "pools": None, "key": None}


# --- 标题相似 -------------------------------------------------------------
# 为什么需要它：实测发现「模特图 vs 平铺图」这种同款不同主图，CLIP 图分能掉到 0.66，
# 但标题几乎一模一样。图分单独用会把真同款误判成空白，所以补一路文本信号，
# 只做「提示复核」，不参与三档判定（避免 N 组那种同标题不同款被强行提档）。
# --- 聚水潭款号清洗 -------------------------------------------------------
# 为什么要洗：jst_dwd 的 i_id 不是干净的款号，实测 949 个 i_id 里 763 个带
# 「产品明细…裸货价品牌标费包装袋」这类费用行尾巴，同一个款还会因包装规格
# （1件/1套/礼盒装）拆成多个 name。直接拿来展示既难看又会重复计数。
# 只做展示与去重口径，不改索引里的 source_key（图片比对靠图，不靠款号）。
_STYLE_CUT = re.compile(r"(文胸|红品|礼盒|常规|套装|单件|裸货|产品明细|1件|1套|1条)")
_STYLE_TAIL_CN = re.compile(r"[\u4e00-\u9fa5]+$")
_BRAND_PREFIX = ("都市丽人", "草本初色", "帕兰朵", "欧迪芬", "古今", "猫人", "浪莎", "婷美", "嫚熙", "红豆")


def clean_style_code(raw) -> str:
    """'猫人MRHZ252C005红品(ZH8011)文胸1-常规款1套' → 'MRHZ252C005'"""
    if not raw:
        return ""
    t = str(raw).strip()
    for b in _BRAND_PREFIX:
        if t.startswith(b):
            t = t[len(b):]
            break
    m = _STYLE_CUT.search(t)
    if m:
        t = t[: m.start()]
        # 「产品明细」前面跟的是供应商简称（GJN35欧酷），是噪音，剥掉
        if m.group(1) in ("产品明细", "裸货"):
            t = _STYLE_TAIL_CN.sub("", t)
    return t.strip(" -_（）()") or str(raw)


_TITLE_NOISE = re.compile(r"[\s\-_/\\·,，。、()（）\[\]【】|+*#:：;；'\"“”~!！?？]+")


def title_bigrams(text) -> set:
    if not text:
        return set()
    s = _TITLE_NOISE.sub("", str(text)).lower()
    if len(s) < 2:
        return {s} if s else set()
    return {s[i:i + 2] for i in range(len(s) - 1)}


def title_dice(a: set, b: set) -> float:
    """字符二元组 Dice 系数，0~1。中文短标题上比编辑距离更稳。"""
    if not a or not b:
        return 0.0
    return 2.0 * len(a & b) / (len(a) + len(b))


def jparse_safe(v):
    """MySQL JSON 列在 pymysql 里是字符串，统一解一次。"""
    if v is None:
        return None
    if isinstance(v, (dict, list)):
        return v
    try:
        return json.loads(v)
    except Exception:
        return None



_JST_PIC_CACHE = {"at": 0.0, "data": None}


def jst_pics() -> dict:
    """聚水潭每个款可用的多张 SKU 图，最多 3 张。

    实测在售文胸 707 个款里只有 48 个有 2 张以上图，覆盖率 6.8%，
    但既然有就摆出来——运营判断「要不要跟这个款」时，多一个角度差别很大。
    """
    now = time.time()
    if _JST_PIC_CACHE["data"] is not None and now - _JST_PIC_CACHE["at"] < 300:
        return _JST_PIC_CACHE["data"]
    try:
        bra = bra_like()
        data = rows(
            """SELECT i_id, pic FROM (
                 SELECT i_id, pic,
                        ROW_NUMBER() OVER (PARTITION BY i_id ORDER BY pic) rn
                 FROM (
                   SELECT DISTINCT s.i_id, s.pic
                   FROM wanpan.jst_v_sku s
                   JOIN wanpan.jst_dwd_mall_item i ON i.i_id = s.i_id
                   WHERE i.remark LIKE %s AND i.remark NOT LIKE %s
                     AND s.pic IS NOT NULL AND s.pic <> ''
                 ) d
               ) t WHERE rn <= 3""", (bra, "下架%"))
        out: dict[str, list[str]] = {}
        for r in data:
            out.setdefault(r["i_id"], []).append(r["pic"])
        _JST_PIC_CACHE.update({"at": now, "data": out})
        return out
    except Exception:
        return {}


_JST_MOD_CACHE = {"at": 0.0, "data": None}


def jst_modified() -> dict:
    """聚水潭每个款的更新日期 {款号: 'YYYY-MM-DD'}。

    运营 2026-12-14：聚水潭可做款那一栏要能看到这个款最近更新于哪天，
    判断它是不是还在维护（久未更新的款可能是停产/停售）。
    """
    now = time.time()
    if _JST_MOD_CACHE["data"] is not None and now - _JST_MOD_CACHE["at"] < 600:
        return _JST_MOD_CACHE["data"]
    try:
        data = rows(
            """SELECT i_id, MAX(modified) AS m
               FROM wanpan.jst_dwd_mall_item
               WHERE modified IS NOT NULL AND modified <> ''
               GROUP BY i_id""")
        out = {str(r["i_id"]): str(r["m"])[:10] for r in data if r.get("m")}
        _JST_MOD_CACHE.update({"at": now, "data": out})
        return out
    except Exception:
        return {}


def index_pools(own_shops: Optional[list] = None) -> dict:
    """各来源在索引里的条数。own_shops 非空时，ods 只数这些店铺。

    运营要「先依照猫人官旗店的来，古今和欧迪芬这些店先不放」——
    我店池收窄后，页面上的「我店在架 N」必须跟着变，否则口径对不上。
    """
    now = time.time()
    shops = tuple(sorted(str(s) for s in (own_shops or []) if s))
    cache_key = shops
    if _POOL_CACHE.get("pools") and _POOL_CACHE.get("key") == cache_key \
            and now - _POOL_CACHE["at"] < 120:
        return _POOL_CACHE["pools"]
    keys_path = os.path.join(INDEX_DIR, "keys.json")
    if not os.path.exists(keys_path):
        return {}
    try:
        with open(keys_path, "r", encoding="utf-8") as f:
            keys = json.load(f)
        pools: dict[str, int] = {}
        for k in keys:
            t = k.get("source_type")
            # 下架款不算「有图可用」，扫描时也已排除，计数要跟着一致
            if t == "jst" and str(k.get("style_code") or k.get("source_key") or "").startswith("下架"):
                continue
            if t == "ods" and shops and str(k.get("shop_name") or "") not in shops:
                continue
            pools[t] = pools.get(t, 0) + 1
        _POOL_CACHE.update({"at": now, "pools": pools, "key": cache_key})
        return pools
    except Exception:
        return {}


def own_shop_list() -> list[dict]:
    """索引里我店各店铺的款数，给前端做「我店范围」选择器。"""
    keys_path = os.path.join(INDEX_DIR, "keys.json")
    if not os.path.exists(keys_path):
        return []
    with open(keys_path, "r", encoding="utf-8") as f:
        keys = json.load(f)
    cnt: dict[str, int] = {}
    for k in keys:
        if k.get("source_type") != "ods":
            continue
        sn = str(k.get("shop_name") or "").strip()
        if sn:
            cnt[sn] = cnt.get(sn, 0) + 1
    return [{"shop_name": s, "count": n} for s, n in sorted(cnt.items(), key=lambda x: -x[1])]


class ScanBody(Strict):
    rank_top: Optional[int] = None
    sales_min: Optional[int] = None
    same_threshold: Optional[float] = None
    similar_threshold: Optional[float] = None
    jst_min: Optional[float] = None
    jst_top_n: Optional[int] = None
    enable_radio_rerank: Optional[bool] = None   # 临时开/关 C-RADIOv4 精排
    enable_experience_model: Optional[bool] = None  # 临时开/关校准经验模型
    # 我店比对范围。传 [] 表示「全部店铺」，传具体店铺名表示只看这些店。
    # 不传则用 config 里的 opportunity.own_shops。
    own_shops: Optional[list[str]] = None


@app.post("/api/opportunities/scan")
def scan_opportunities(body: ScanBody = ScanBody(), user: User = Depends(current_user)):
    idx = load_index()
    if idx is None:
        raise api_error(503, "INDEX_NOT_READY",
                        "机会点识别需要图片向量索引。请先运行 build_index.py 建库（需包含 ods 来源），"
                        "接口不会用假分数代替。")

    import numpy as np

    oc = CFG["opportunity"]
    rank_top = int(body.rank_top or oc["rank_top"])
    sales_min = int(body.sales_min or oc["sales_min"])
    same_thr = float(body.same_threshold or oc["same_threshold"])
    sim_thr = float(body.similar_threshold or oc["similar_threshold"])
    # 双轨制（2026-12-12）：主索引固定为原 DINOv2 768维，负责找相似/分档（阈值 0.94/0.80）；
    # 投影索引只当「同款裁判」（阈值 0.925），不参与分档。不再从投影 meta 覆盖阈值。
    # 双模型融合分的专用阈值（尺度比纯 DINOv2 高，必须分开）
    fused_same_thr = float(oc.get("fused_same_threshold", same_thr))
    fused_sim_thr = float(oc.get("fused_similar_threshold", sim_thr))
    jst_min = float(body.jst_min or oc["jst_min"])
    # 注意不能写 `oc.get("margin_min") or 0.02` —— 0.0 是 falsy，会被兜回 0.02，
    # 而现在刻意把门槛设成 0（融合后 margin 已失效，见 config 注释）
    _mm = oc.get("margin_min")
    margin_min = float(0.02 if _mm is None else _mm)
    jst_top_n = int(body.jst_top_n or oc["jst_top_n"])
    own_top_n = int(oc.get("own_top_n") or 3)

    t0 = time.time()
    hot = pick_market_hot(rank_top, sales_min)
    # 竞品采集会抓到自己店的商品（实测 comp 池里有 miiow猫人官方旗舰店 19 条、
    # 欧迪芬官方旗舰店 8 条）。自己跟自己比必然判同款，会把「已有同款」虚高，
    # 而且这条记录对运营毫无意义（他本来就在卖）。
    # 注意只能按**店铺全名精确**排除：`MiiOW猫人内衣旗舰店`（大写）是竞店，
    # 和 `miiow猫人官方旗舰店` 不是一家，按品牌模糊排除会把竞店一起误杀。
    my_shop_names = {x["shop_name"] for x in own_shop_list()}
    hot_all = len(hot)
    if my_shop_names:
        hot = [r for r in hot if str(r.get("shop_name") or "") not in my_shop_names]
    self_excluded = hot_all - len(hot)
    verdicts = load_opp_verdicts(user)

    keys = idx["keys"]
    vecs = idx["vectors"]
    pos = {(k.get("source_type"), str(k.get("source_key"))): i for i, k in enumerate(keys)}
    own_shops = [str(s).strip() for s in
                 (body.own_shops if body.own_shops is not None else (oc.get("own_shops") or []))
                 if str(s).strip()]
    own_idx = np.array(
        [i for i, k in enumerate(keys)
         if k.get("source_type") == "ods"
         and (not own_shops or str(k.get("shop_name") or "") in own_shops)],
        dtype=np.int64)
    # 「下架xxx」是聚水潭停售款的命名方式，不能当可做款推荐；
    # 老索引里混进过（build_index 已修，但重建要 45 分钟），这里先兜住。
    jst_idx = np.array(
        [i for i, k in enumerate(keys)
         if k.get("source_type") == "jst"
         and not str(k.get("style_code") or k.get("source_key") or "").startswith("下架")],
        dtype=np.int64)
    if own_idx.size == 0 or jst_idx.size == 0:
        raise api_error(503, "INDEX_INCOMPLETE",
                        "索引里缺少 ods 或 jst 来源，无法做机会点识别。请用 "
                        "--source jst,comp,rank,search,ods 重新建库。",
                        {"ods": int(own_idx.size), "jst": int(jst_idx.size),
                         "own_shops": own_shops})

    located, skipped = [], []
    for r in hot:
        i = pos.get((r["source_type"], str(r["source_key"])))
        if i is None:
            skipped.append(r)
        else:
            located.append((r, i))
    if not located:
        raise api_error(409, "NO_MARKET_IN_INDEX",
                        "爆款商品一个都不在索引里，可能索引版本早于市场数据",
                        {"hot": len(hot), "skipped": len(skipped)})

    m_pos = np.array([i for _, i in located], dtype=np.int64)
    M = vecs[m_pos]                       # (m, 512)

    # 2026-12-15 运营要求：市场款不做图分去重。
    # 原逻辑：榜单/竞店两套 item_id 不重合，同一商品会出现两次，图分 ≥0.975 合并成一条。
    # 运营明确「市场款不进行图分去重」，所以这里保留 dup_n=0，不再合并、不丢弃任何市场款。
    dup_n = 0

    # 纯结构分：条件否决要用它，不能用融合分（融合分被纹理拉高了）
    S_clip_own = zone_scores(M, vecs[own_idx], idx)
    S_own = blend_scores(S_clip_own, idx, m_pos, own_idx)
    # 颜色分（HSV 直方图）当前不参与判定：DINO 已经够强，且颜色索引行数对不上。
    # 需要用时重建 color.npy 后把这里接回判定。

    # 我店最近邻：单点 argmax 在文胸类目不稳定（整店风格相近时分数普遍偏高），
    # 所以多取几个，用"有多少个近邻都过线"作为可信度提示，不作为判定依据。
    k_own = min(own_top_n, own_idx.size)
    own_part = np.argpartition(-S_own, kth=k_own - 1, axis=1)[:, :k_own]
    own_scores_top = np.take_along_axis(S_own, own_part, axis=1)
    o_order = np.argsort(-own_scores_top, axis=1)
    own_part = np.take_along_axis(own_part, o_order, axis=1)
    own_scores_top = np.take_along_axis(own_scores_top, o_order, axis=1)

    own_best = own_part[:, 0]
    own_best_score = own_scores_top[:, 0]

    jst_clear_fallback_thr = float(oc.get("jst_clear_fallback_thr", 0.85))
    jst_low_penalty = float(oc.get("jst_low_penalty", 0.02))

    # 2026-12-17：v3 空间 + 新人工判定重新实验（555 对聚水潭判定）：
    #   纯结构分 AUC 0.8603 > 结构0.4+纹理0.6 的 0.8220；纹理在 v3 下反而稀释排序。
    #   多图覆盖仅 16%、且叠加后 AUC 0.8598 无提升 —— 停用多图加分。
    # 2026-12-17 晚 运营定：结构 0.9 + 颜色 0.1（HSV 18 维余弦；AUC 0.8603 → 0.8633），阈值单独标定 0.65。
    S_jst = zone_scores(M, vecs[jst_idx], idx)
    try:
        _C = idx.get("color")
        if _C is not None and _C.shape[0] == len(keys):
            _cm = _C[m_pos].astype("float32")
            _cj = _C[jst_idx].astype("float32")
            _cm_ok = (np.abs(_cm).sum(axis=1) > 0)[:, None]
            _cj_ok = (np.abs(_cj).sum(axis=1) > 0)[None, :]
            _csim = _cm @ _cj.T
            S_jst = np.where(_cm_ok & _cj_ok, 0.9 * S_jst + 0.1 * _csim, S_jst)
    except Exception as _e:
        print(f"[warn] 聚水潭颜色融合跳过：{type(_e).__name__} {_e}")

    # 多图最佳分：聚水潭一个款常有多张图（不同颜色/角度），跟市场图逐张比取最高。
    # 只比主图会因为颜色不对掉分，明明有货也查不出来。
    try:
        _mV, _mK = jst_multi_index()
        if False and _mV is not None and _mK:   # 2026-12-17 实验：多图无提升，停用（代码保留）
            _by_style: dict[str, list[int]] = {}
            for _ri, (_style, _url) in enumerate(_mK):
                _by_style.setdefault(str(_style), []).append(_ri)
            _sim_multi = M @ _mV.T                      # (市场款, 多图) 都是 L2 归一化
            for _col, _gi in enumerate(jst_idx):
                _rows = _by_style.get(str(keys[int(_gi)].get("style_code") or ""))
                if not _rows:
                    continue
                S_jst[:, _col] = np.maximum(S_jst[:, _col], _sim_multi[:, _rows].max(axis=1))
    except Exception as e:
        print(f"[warn] 聚水潭多图加分跳过：{type(e).__name__} {e}")

    # 聚水潭分级候选池（2026-12-11）：优先 MR 清晰款，低质小图仅在清晰池没货时兜底。
    # 小样本验证：限定清晰款后 Top1-Top2 分差中位 0→0.006，差<0.01 占比 82%→67%。
    # 不改模型/阈值，只给低质候选一个惩罚分，让它们默认不抢 Top1。
    try:
        from jst_pool import load_pools
        clear_idx, fallback_idx = load_pools(jst_idx, keys)
        if fallback_idx is not None and len(clear_idx):
            # 清晰池在 jst_idx 中的行位置
            clear_pos = np.array([np.where(jst_idx == gi)[0][0] for gi in clear_idx], dtype=np.int64)
            clear_best = S_jst[:, clear_pos].max(axis=1)   # 每条市场款在清晰池的最高分
            low_pos = np.array([p for p in range(len(jst_idx)) if p not in set(clear_pos.tolist())],
                               dtype=np.int64)
            # 低质图统一扣分：清晰款分接近时优先清晰款；
            # 清晰池完全没像的款，低质图即使扣了分仍高于它，自然兜底。
            # 例：清晰0.90 vs 低质0.92→扣后0.86，选清晰；清晰0.70 vs 低质0.85→扣后0.79，兜底生效。
            S_jst[:, low_pos] -= jst_low_penalty
    except Exception:
        pass  # 名单/工具异常时退回原逻辑（全部候选平权）

    # 图分 Top20 作为标题复核的候选池：真同款的图即使排到第 10 名，标题也能把它捞回来
    k_pool = min(20, own_idx.size)
    pool_part = np.argpartition(-S_own, kth=k_pool - 1, axis=1)[:, :k_pool]
    _bg_cache: dict[int, set] = {}

    def bg_of(i: int) -> set:
        v = _bg_cache.get(i)
        if v is None:
            v = title_bigrams(keys[i].get("item_name") or keys[i].get("style_code"))
            _bg_cache[i] = v
        return v

    # 2026-12-17：聚水潭一个款号常对应多个 SKU 行（同 style_code），前端按款号去重后
    # 5 个原始候选可能只剩 3 个。先多取一些（4 倍，至少 20）再按款号去重取前 jst_top_n。
    k_jst = min(max(jst_top_n * 4, 20), jst_idx.size)
    jst_part = np.argpartition(-S_jst, kth=k_jst - 1, axis=1)[:, :k_jst]
    jst_scores = np.take_along_axis(S_jst, jst_part, axis=1)
    order = np.argsort(-jst_scores, axis=1)
    jst_part = np.take_along_axis(jst_part, order, axis=1)
    jst_scores = np.take_along_axis(jst_scores, order, axis=1)

    # ---- C-RADIOv4 精排：对每条市场款的 Top1 我店候选重打分 ------------------
    # 纯 CPU 无法全量建 C-RADIO 索引（实测 90-180 分钟），所以只对 Top1 对精排：
    # DINOv2 全库粗排定 Top1（现有索引，快），C-RADIOv4 精排这 1100 对（约 10 分钟，
    # 且带磁盘缓存，二次扫描秒级）。融合分用于判档和排序。
    radio_weight = float(oc.get("radio_weight", 0.30))
    use_experience_model = bool(body.enable_experience_model if body.enable_experience_model is not None
                                else oc.get("enable_experience_model", True))
    # 双轨制：主索引是原尺度，经验模型可正常用；投影只当同款裁判，不影响它。
    use_metric_judge = bool(oc.get("enable_metric_judge", True))
    METRIC_SAME_THR = float(oc.get("metric_same_threshold", 0.925))
    use_radio = bool(body.enable_radio_rerank if body.enable_radio_rerank is not None
                     else oc.get("enable_radio_rerank", False))
    radio_scores = [None] * len(located)
    if use_radio:
        try:
            from radio_rerank import RadioReranker
            rr = RadioReranker.get()
            pairs = []
            for n, (r, _) in enumerate(located):
                m_url = r.get("img_url")
                o_url = keys[int(own_idx[own_best[n]])].get("img_url")
                pairs.append((m_url, o_url))
            print(f"      C-RADIOv4 精排 {len(pairs)} 对（缓存命中会自动跳过）", flush=True)
            radio_scores = rr.score_pairs(pairs)
            rr.save()
            print(f"      精排完成，缓存 {len(rr.cache)} 条", flush=True)
        except Exception as e:
            print(f"[warn] C-RADIOv4 精排失败，回退纯 DINOv2：{type(e).__name__} {e}")
            radio_scores = [None] * len(located)
            use_radio = False

    run_id = f"scan_{datetime.now():%Y%m%d_%H%M%S}"
    _pics = jst_pics() or {}

    def pics_of(style_code) -> list:
        if not style_code:
            return []
        return _pics.get(str(style_code), [])[:3]

    stats = {"hot": len(hot), "located": len(located) + dup_n, "dedup_dropped": dup_n,
             "self_excluded": self_excluded,
             "skipped": len(skipped),
             "already_covered": 0, "high_similar": 0, "weak_similar": 0, "blank": 0}

    payloads = []
    for n, (r, _) in enumerate(located):
        own_k = keys[int(own_idx[own_best[n]])]
        # 先对齐到 4 位再判档：库里 own_best_score 是 decimal(6,4)，
        # 不 round 会出现「页面显示 92.0%、却被判成相似款」这种自相矛盾（0.91996）
        sc_dino = round(float(own_best_score[n]), 4)
        sc_radio = radio_scores[n] if (use_radio and radio_scores[n] is not None) else None
        # 融合分：视觉75%+语义25% 的 C-RADIO 只对 Top1 精排，与 DINOv2 粗排分加权。
        # 两套模型尺度接近（都在 0.8~0.98），可直接加权；阈值单独配置以便校准。
        if sc_radio is not None:
            sc = round((1 - radio_weight) * sc_dino + radio_weight * float(sc_radio), 4)
        else:
            sc = sc_dino
        # 近邻间隔：Top1 与 Top5 的差。真同款在我店池里是孤立的高分；
        # 「同结构不同款」则是一片同风格款挤在一起，Top1 并不特殊。
        # 2026-12-06 抽 20 条看图验证（sample_new_index.py）：
        #   s1≥0.95 且 margin≥0.02  抽 8 条，基本全是真同款
        #   s1∈[0.95,0.96) 且 margin<0.02  抽 8 条，8/8 全是不同款
        #     （猫人无痕小胸聚拢 ↔ 猫人哺乳前开扣、赵今麦同款 ↔ 浪莎无钢圈）
        # 所以同款必须是「分数过线」且「interval 够大」两个条件同时成立。
        margin = round(float(own_scores_top[n][0] - own_scores_top[n][-1]), 4)

        # 用对应尺度的阈值判档：有 C-RADIO 精排分就用融合阈值，否则用 DINOv2 阈值。
        thr_same = fused_same_thr if sc_radio is not None else same_thr
        thr_sim = fused_sim_thr if sc_radio is not None else sim_thr
        base_same = sc >= thr_same        # 纯阈值兜底（模型不可用时用它）
        jbest = round(float(jst_scores[n][0]), 4)
        jk = keys[int(jst_idx[jst_part[n][0]])]

        # 标题复核：只在图分 Top20 里找，标题最像的那个。
        # 放在分档之前算，因为 0.85 以上要参与判定（2026-12-04 用 35 条人工判定验过：
        # ≥0.85 的同款率 13/15 = 87%，图分同款组均值 0.8301、不同款组 0.8349 几乎没区分度）。
        m_bg = title_bigrams(r["title"])
        tbest, tbest_i = 0.0, None
        if m_bg:
            for j in pool_part[n]:
                d = title_dice(m_bg, bg_of(int(own_idx[j])))
                if d > tbest:
                    tbest, tbest_i = d, int(own_idx[j])
        tk = keys[tbest_i] if tbest_i is not None else {}

        # ---- 经验模型判定（2026-12-11 上线）----------------------------------
        # 827 条人工判定训练出的逻辑回归：输入 DINOv2 相似分 + 标题 dice，
        # 5 随机种子验证稳定优于纯阈值（准确 .851→.863，精确 .817→.838）。
        # 硬约束：视觉分必须过「相似线」才允许模型说同款——防止把低分款硬拉成同款。
        # 模型不可用/关闭时自动退回纯阈值 base_same。
        # ---- 同款判定优先级（2026-12-12 理顺，避免多模型对冲）----------------
        # 1) 投影裁判（AUC 0.91，最强）——只在原分数过相似线时启动
        # 2) 经验模型（AUC ~0.86，且偏保守）——仅在投影不可用时兜底
        # 3) 纯阈值 0.94 —— 最后兜底
        # 注意：投影可用时【直接跳过】经验模型，不做两套都算再取其一——
        # 那样白算一遍还容易让人误以为两者在"投票"。实测分歧193条里投影对89%、经验对11%，
        # 投影明显更强，所以它是唯一裁判。
        # 分档的相似/空白仍由【原分数】决定（投影会压缩相似带，不能用于找相似）。
        is_same = base_same            # 默认兜底：纯阈值
        p_same = p_judge = None
        # ---- 库图自查短路（2026-12-12）------------------------------------------
        # 查询图本身就在库里 = 同一张图，直接判同款，无需投影裁判/经验模型。
        # 文档标准 0.9999；实测同图有 0.9992/0.9996 的浮点误差，用 0.999 兜住。
        # 用 sc_dino（纯视觉原分）判断，不受 C-RADIO 融合尺度影响。
        exact_same = sc_dino >= float(oc.get("exact_same_threshold", 0.999))
        if exact_same:
            is_same = True
        elif IS_DINOV3:
            # DINOv3 模式：V2 投影裁判的 key 顺序对不上，禁用；经验模型也是 V2 分数
            # 训练的，尺度不符，一并禁用。改用 DINOv3 原始分 + 专属阈值 0.94
            # （1063 对金标准标定：acc 0.862 / prec 0.826 / rec 0.548）。
            is_same = sc_dino >= float(oc.get("dinov3_same_threshold", 0.94))
        elif use_metric_judge and sc >= thr_sim:
            try:
                from metric_judge import same_score as mj_score
                p_judge = mj_score(int(own_idx[own_best[n]]), int(m_pos[n]))
            except Exception:
                p_judge = None
        if p_judge is not None:
            is_same = p_judge >= METRIC_SAME_THR
        elif use_experience_model and sc >= thr_sim and not IS_DINOV3:
            try:
                from same_predict import same_prob
                p_same = same_prob(sc, tbest)
            except Exception:
                p_same = None
            if p_same is not None:
                is_same = p_same >= 0.5

        level = "same" if is_same else ("similar" if sc >= thr_sim else "none")

        title_flag = ""
        if tbest >= 0.85 and tbest_i == int(own_idx[own_best[n]]) and is_same:
            title_flag = "both_agree"      # 图和标题同时指向同一条，可信度最高
        elif tbest >= 0.85:
            title_flag = "title_same"      # 标题几乎逐字一致
        elif tbest >= 0.70:
            title_flag = "title_like"      # 标题高度相似，但套话多，单独不足以判定

        # 标题彻底不参与判定 —— 2026-12-06 复核线上唯一批次找出了误判来源：
        # 图分 <0.92 却被判「已有同款」的 16 条，全部由 title≥0.85 / blend≥0.80 推上来。
        # 其中「草本初色少女内衣」↔「猫人少女内衣」(blend 0.9055)、
        # 「都市丽人睡眠内衣」↔「猫人孕妇内衣」(blend 0.9168) 正是运营明确否掉的「不是一个款」。
        # 运营第一轮就说过「标题没有参考意义」，此前只删了前端显示、判定链路还在用，这次一并拆掉。
        # tbest 仍算出来写库，但只作人工复核参考，不参与 otype。
        blend = 0.5 * sc + 0.5 * tbest

        # 近邻间隔：真同款在我店池里是「孤立的高分」，同风格模糊带则是一串挤在一起。
        # 实测（probe_margin.py，线上 1038 条）：不同款 margin 中位 0.0069/0.0078，
        # 同款 0.0450，差 6 倍。这里只写进 own_top_json 供页面展示「我店有几个像是同款」，
        # 不参与分档 —— 同一款开多链接铺货时 margin 天然小，硬卡会误杀真同款。
        covered_by = "image" if level == "same" else ""   # varchar(8)：只记 image/human，模型来源记在 same_source
        # 四档：完全按我店相似度分层（运营要的是"我店到底有没有接近的"，不是聚水潭有无货）。
        # 同款判定走经验模型（有 p_same 时），其余档位仍按分数分层。
        if is_same:
            otype = "already_covered"
        elif sc >= float(oc.get("high_similar_threshold", 0.45)):
            otype = "high_similar"
        elif sc >= thr_sim:
            otype = "weak_similar"
        else:
            otype = "blank"

        # 人工判定优先于任何算法：运营点过「其实是不同款」的，以后每次扫描都直接降档；
        # 点过「确认同款」的，以后都归到已有同款，不再占复核位置。
        _hv_rec = match_opp_verdict(verdicts, r.get("source_type"), r.get("source_key"),
                                    r.get("shop_name"), r.get("title"), own_k.get("source_key"))
        hv = _hv_rec["verdict"] if _hv_rec else None
        if hv == "diff" and otype == "already_covered":
            otype = "high_similar" if sc >= float(oc.get("high_similar_threshold", 0.45)) else "blank"
            covered_by = ""
        elif hv == "same" and otype != "already_covered":
            otype = "already_covered"
            covered_by = "human"
        elif hv == "similar":
            # 2026-12-17 运营：有些款模型分低被判空白，但人工看是「高度相似、可借鉴」；
            # 这类人工放「高度相似」档（训练标签仍是 diff=不同款，作为 hard negative）。
            otype = "high_similar"
            covered_by = ""
        stats[otype] += 1

        heat = hot_score(r, rank_top, sales_min)
        covered = otype == "already_covered"
        # 用 .get 兜底：人工判定把「同款」改成「其实是不同款」时，level 仍是 same 但
        # otype 已不是 already_covered，硬查字典会 KeyError（2026-12-06 扫描 500 才暴露）。
        # 优先级：完全空白最该做；高度相似要人工比对，权重居中；弱相似低权重
        coef = {"already_covered": 0.0, "high_similar": 0.6,
                "weak_similar": 0.4, "blank": 1.0}.get(otype, 0.5)
        able = 1.0 if jbest >= jst_min else 0.55
        priority = round(100 * heat * coef * able, 2)

        top_json = [
            {"style_code": keys[int(jst_idx[jst_part[n][j]])].get("style_code"),
             "source_key": keys[int(jst_idx[jst_part[n][j]])].get("source_key"),
             "img_url": keys[int(jst_idx[jst_part[n][j]])].get("img_url"),
             "images": pics_of(keys[int(jst_idx[jst_part[n][j]])].get("style_code")),
             "score": round(float(jst_scores[n][j]), 4)}
            for j in range(k_jst)
        ]
        # 按款号去重（同款多 SKU 只留分最高的一条），再取前 jst_top_n 个不同款
        _seen = {}
        for _t in top_json:
            _code = clean_style_code(_t.get("style_code"))
            _prev = _seen.get(_code)
            if _prev is None or float(_t.get("score") or 0) > float(_prev.get("score") or 0):
                _seen[_code] = _t
        top_json = sorted(_seen.values(), key=lambda x: float(x.get("score") or 0), reverse=True)[:jst_top_n]
        own_top_json = [
            {"source_key": keys[int(own_idx[own_part[n][j]])].get("source_key"),
             "item_id": keys[int(own_idx[own_part[n][j]])].get("item_id"),
             "style_code": keys[int(own_idx[own_part[n][j]])].get("style_code"),
             "title": keys[int(own_idx[own_part[n][j]])].get("item_name"),
             "img_url": keys[int(own_idx[own_part[n][j]])].get("img_url"),
             "score": round(float(own_scores_top[n][j]), 4)}
            for j in range(k_own)
        ]

        # 同组合并：我店同一件货常开多个链接（不同颜色/不同标题），Top8 里会出现好几张几乎一样的图。
        # 互相相似度 >= 0.96 的合并成一组，只留分数最高的那个做代表，并记 group_n。
        # 这样运营看到的是「我店有 3 组最像的」，而不是「8 个候选里有 5 个是同一件」。
        if len(own_top_json) > 1:
            try:
                g_idx = [int(own_idx[own_part[n][j]]) for j in range(k_own)]
                GV = vecs[g_idx]
                GS = blend_scores(zone_scores(GV, GV, idx), idx,
                                  np.array(g_idx, dtype=np.int64), np.array(g_idx, dtype=np.int64))
                used = [False] * k_own
                merged = []
                for a in range(k_own):
                    if used[a]:
                        continue
                    used[a] = True
                    grp = [own_top_json[a]]
                    for b in range(a + 1, k_own):
                        if not used[b] and float(GS[a, b]) >= 0.96:
                            used[b] = True
                            grp.append(own_top_json[b])
                    if len(grp) > 1:
                        grp[0]["group_n"] = len(grp)
                        grp[0]["group_members"] = [g.get("source_key") for g in grp]
                    merged.append(grp[0])
                own_top_json = merged
            except Exception:
                pass      # 合并失败不影响主流程，保留原始 Top-N

        near_n = int((own_scores_top[n] >= thr_same).sum())

        title_json = json.dumps({
            "source_key": tk.get("source_key"), "title": tk.get("item_name"),
            "img_url": tk.get("img_url"), "score": round(tbest, 4),
        }, ensure_ascii=False) if tbest_i is not None else None

        payloads.append((
            user.owner_id, run_id, r["source_type"], str(r["source_key"]), r["item_id"],
            r.get("item_url"), r["shop_name"], r["title"], r["img_url"], r["price"], r["sales"],
            r["rank_no"], r["hot_reason"],
            own_k.get("source_key"), own_k.get("item_id") or own_k.get("source_key") or own_k.get("style_code"),
            own_k.get("item_name"), own_k.get("img_url"), round(sc, 4), level,
            covered_by or None,
            json.dumps(own_top_json, ensure_ascii=False), near_n,
            round(tbest, 4), title_flag, title_json,
            jk.get("style_code"), jk.get("img_url"), round(jbest, 4),
            json.dumps(top_json, ensure_ascii=False), r.get("est_list_date"),
            r.get("collected_at"),
            r.get("new_tier"), r.get("sales_raw"), r.get("pay_buyers"),
            sc_dino, sc_radio, (p_judge if p_judge is not None else p_same),
            ("human" if covered_by == "human" else
             ("exact" if exact_same else
              ("dinov3" if (IS_DINOV3 and is_same) else
               ("metric" if (p_judge is not None and is_same) else
                ("experience" if (p_same is not None and is_same) else
                 ("image" if is_same else None)))))), otype, priority,
        ))

    with tx() as c, c.cursor() as cur:
        cur.executemany(
            """INSERT INTO yingd.selection_opportunities
               (owner_id, run_id, market_source_type, market_source_key, market_item_id, market_item_url,
                market_shop_name, market_title, market_img_url, market_price, market_sales,
                market_rank_no, hot_reason, own_best_source_key, own_best_item_id,
                own_best_title, own_best_img_url, own_best_score, match_level, covered_by,
                own_top_json, own_near_n, own_title_score, own_title_flag, own_title_json,
                jst_best_style_code, jst_best_img_url, jst_best_score, jst_top_json,
                market_est_list_date, market_data_date, market_new_tier, market_sales_raw, market_pay_buyers,
                own_dino_score, own_radio_score, same_prob, same_source,
                opportunity_type, priority_score)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
               ON DUPLICATE KEY UPDATE
                 own_best_score=VALUES(own_best_score), match_level=VALUES(match_level),
                 covered_by=VALUES(covered_by),
                 own_top_json=VALUES(own_top_json), own_near_n=VALUES(own_near_n),
                 own_title_score=VALUES(own_title_score), own_title_flag=VALUES(own_title_flag),
                 own_title_json=VALUES(own_title_json),
                 jst_best_style_code=VALUES(jst_best_style_code),
                 jst_best_score=VALUES(jst_best_score), jst_top_json=VALUES(jst_top_json),
                 market_item_url=VALUES(market_item_url),
                 market_est_list_date=VALUES(market_est_list_date),
                 market_data_date=VALUES(market_data_date),
                 market_new_tier=VALUES(market_new_tier),
                 market_sales_raw=VALUES(market_sales_raw),
                 market_pay_buyers=VALUES(market_pay_buyers),
                 own_dino_score=VALUES(own_dino_score), own_radio_score=VALUES(own_radio_score),
                 same_prob=VALUES(same_prob), same_source=VALUES(same_source),
                 opportunity_type=VALUES(opportunity_type),
                 priority_score=VALUES(priority_score), updated_at=NOW()""",
            payloads)

    log_action(user, "status", "opportunity_run", run_id, detail=stats)
    return {
        "run_id": run_id,
        "took_ms": int((time.time() - t0) * 1000),
        "params": {"rank_top": rank_top, "sales_min": sales_min, "same_threshold": same_thr,
                   "similar_threshold": sim_thr, "jst_min": jst_min, "jst_top_n": jst_top_n,
                   "own_top_n": own_top_n, "own_shops": own_shops},
        "index_version": idx["meta"].get("version"),
        "stats": stats,
        "pools": {"own_ods": int(own_idx.size), "jst": int(jst_idx.size),
                  "own_shops": own_shops},
        "note": "相似分只用于排序与分档，是否同款仍需人工判定",
    }


@app.get("/api/own/similar")
def own_similar(
    user: User = Depends(current_user),
    own_key: str = Query(..., description="我店商品 product_id"),
    top_n: int = Query(8, ge=1, le=20),
    min_score: Optional[float] = None,
):
    """给「我店的一个款」查两件事：它在聚水潭对应哪个款号、市场上有哪些款跟它像。

    运营原话：
      「我店里在做的款在聚水潭是能找到款号的」
      「店里的找到相似款和市场的一样要相似度匹配，还有其他相似款一并显示出来」

    所以这里刻意复用与「市场款 → 我店款」完全相同的索引和分区比对口径（同一份向量、
    同一套阈值），不另立标准；市场池只取 comp/rank/search，把 ods 排除掉，
    否则会把自己店的姐妹链接当成"市场相似款"返回。

    聚水潭款号来自 selection_own_style_map（款号 token 精确匹配，精度 100%），
    没有映射就返回空数组，**不拿图分去猜款号** —— 猜错会让运营照着错误的货下单。
    """
    idx = load_index()
    if idx is None:
        raise api_error(503, "INDEX_NOT_READY", "以图搜款索引尚未构建，接口不会返回伪造分数。")

    import numpy as np

    t0 = time.time()
    keys = idx["keys"]
    pos = {(k.get("source_type"), str(k.get("source_key"))): i for i, k in enumerate(keys)}
    i = pos.get(("ods", str(own_key)))
    if i is None:
        raise api_error(404, "NOT_IN_INDEX",
                        "这个我店商品不在当前索引版本里。可能没通过图片闸门，或索引是旧的，请重建索引。")

    k = keys[i]
    own = {
        "source_key": k.get("source_key"),
        "style_code": k.get("style_code"),
        "title": k.get("item_name"),
        "img_url": k.get("img_url"),
        "shop_name": k.get("shop_name"),
    }

    # 聚水潭款号：只认精确映射，没有就空着
    jst_rows = rows(
        """SELECT jst_style_code, jst_raw_code, jst_name, jst_brand, jst_img_url, match_token
           FROM yingd.selection_own_style_map
           WHERE owner_id=%s AND own_source_key=%s
           ORDER BY jst_style_code""", (user.owner_id, str(own_key)))
    own["jst_codes"] = [
        {"style_code": r["jst_style_code"], "raw_code": r["jst_raw_code"],
         "name": r["jst_name"], "brand": r["jst_brand"], "img_url": r["jst_img_url"],
         "matched_token": r["match_token"]}
        for r in jst_rows
    ]

    # 市场相似款：市场池 = comp/rank/search，排除 ods
    mkt_idx = np.array([j for j, kk in enumerate(keys)
                        if kk.get("source_type") in ("comp", "rank", "search")], dtype=np.int64)
    if mkt_idx.size == 0:
        raise api_error(503, "INDEX_INCOMPLETE", "索引里没有市场来源，无法查相似款。")

    sims = blend_scores(
        zone_scores(idx["vectors"][mkt_idx], idx["vectors"][i].reshape(1, -1), idx),
        idx, mkt_idx, np.array([i], dtype=np.int64)).ravel()
    thr = float(min_score if min_score is not None else CFG["opportunity"]["similar_threshold"])
    take = min(top_n, mkt_idx.size)
    order = np.argsort(-sims)[:take]

    cand = []
    for o in order:
        sc = float(sims[int(o)])
        if sc < thr:
            continue
        kk = keys[int(mkt_idx[int(o)])]
        cand.append({
            "source_type": kk.get("source_type"),
            "source_key": str(kk.get("source_key")),
            "item_id": kk.get("item_id"),
            "shop_name": kk.get("shop_name"),
            "title": kk.get("item_name"),
            "img_url": kk.get("img_url"),
            "score": round(sc, 4),
            "same": sc >= float(CFG["opportunity"]["same_threshold"]),
        })

    # 补价格销量：索引里只存了图和标题，价格销量还在业务表里
    for t in ("comp", "rank", "search"):
        ids = [c["source_key"] for c in cand if c["source_type"] == t]
        if not ids:
            continue
        ph = ",".join(["%s"] * len(ids))
        if t == "comp":
            extra = rows(f"""SELECT item_id, MAX(item_title) ttl, MAX(price) price, MAX(sales_num) sales
                             FROM yingd.tb_comp_shop_goods WHERE item_id IN ({ph})
                             GROUP BY item_id""", ids)
        elif t == "search":
            # 2026-12-10：search 来源已从 tb_search_goods(s:MD5图片) 换成竞店新品，
            # source_key 现在就是 item_id，按 item_id 查竞店新品表补价格与付款人数。
            extra = rows(f"""SELECT item_id, MAX(item_title) ttl, MAX(price) price, MAX(sales_num) sales
                             FROM yingd.tb_jingdian_xinpin WHERE item_id IN ({ph})
                             GROUP BY item_id""", ids)
        else:  # rank
            extra = rows(f"""SELECT item_id, MAX(item_title) ttl, MAX(pay_buyers) sales
                             FROM yingd.sc_market_rank WHERE item_id IN ({ph})
                             GROUP BY item_id""", ids)
        mp = {str(r["item_id"]): r for r in extra}
        for c in cand:
            if c["source_type"] != t:
                continue
            e = mp.get(c["source_key"])
            if not e:
                continue
            # 索引里 rank/search 两个来源建库时没写 item_name，标题从业务表补
            if not c.get("title") and e.get("ttl"):
                c["title"] = e["ttl"]
            if e.get("price") is not None:
                c["price"] = float(e["price"])
            if e.get("sales") is not None:
                c["sales"] = int(e["sales"])

    return {
        "own": own,
        "market": cand,
        "count": len(cand),
        "took_ms": int((time.time() - t0) * 1000),
        "params": {"top_n": top_n, "min_score": thr},
        "index_version": idx["meta"].get("version"),
        "note": "相似分只用于排序与分档，是否同款仍需人工判定",
    }


_CALIB_DDL = """
CREATE TABLE IF NOT EXISTS `yingd`.`selection_calib_pairs` (
  `id` BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  `owner_id` VARCHAR(64) NOT NULL,
  `pair_key` VARCHAR(191) NOT NULL,
  `run_id` VARCHAR(64) NULL,
  `market_source_type` VARCHAR(32) NULL,
  `market_source_key` VARCHAR(191) NULL,
  `market_title` VARCHAR(500) NULL,
  `market_img_url` VARCHAR(1000) NULL,
  `market_shop_name` VARCHAR(128) NULL,
  `own_source_key` VARCHAR(191) NULL,
  `own_title` VARCHAR(500) NULL,
  `own_img_url` VARCHAR(1000) NULL,
  `score` DECIMAL(6,4) NULL,
  `clip_score` DECIMAL(6,4) NULL,
  `tex_score` DECIMAL(6,4) NULL,
  `verdict` VARCHAR(16) NULL,
  `note` VARCHAR(255) NULL,
  `judged_at` DATETIME NULL,
  `created_at` DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_owner_pair` (`owner_id`,`pair_key`),
  KEY `idx_owner_verdict` (`owner_id`,`verdict`),
  KEY `idx_owner_score` (`owner_id`,`score`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci
"""


def ensure_calib_table():
    try:
        with conn().cursor() as cur:
            cur.execute(_CALIB_DDL)
    except Exception as e:
        print(f"[warn] 校准表创建失败：{e}")


class CalibJudgeBody(Strict):
    pair_key: str
    verdict: str                      # same / diff / "" (撤销)
    note: Optional[str] = None
    tag: Optional[str] = None         # 可选：拍摄方式差异 / 颜色不同 / 杯型不同 …


@app.get("/api/calib/batch")
def calib_batch(
    user: User = Depends(current_user),
    n: int = Query(20, ge=4, le=40),
    by: str = Query("spread"),        # spread=按分数分层铺开；random=纯随机；undo=只看已判的
):
    """给运营一批待判定的样本。

    为什么按分数分层而不是纯随机：纯随机抽 20 条会全落在 0.88–0.92 这个最密的区间，
    对定阈值没用。分层能把「明显同款 / 边界 / 明显不同」都覆盖到，一刀切的位置才画得准。
    """
    ensure_calib_table()
    run = scalar("SELECT run_id FROM yingd.selection_opportunities WHERE owner_id=%s "
                 "ORDER BY id DESC LIMIT 1", (user.owner_id,))
    if not run:
        return {"run_id": None, "items": [], "note": "还没有扫描过"}

    judged = {r["pair_key"] for r in private(
        "SELECT pair_key FROM yingd.selection_calib_pairs WHERE owner_id=%s AND verdict IS NOT NULL",
        (user.owner_id,))}

    if by == "undo":
        rows_ = private(
            """SELECT * FROM yingd.selection_calib_pairs WHERE owner_id=%s AND verdict IS NOT NULL
               ORDER BY judged_at DESC LIMIT %s""", (user.owner_id, n))
        return {"run_id": run, "items": [_calib_out(r) for r in rows_], "note": "已判定过的样本"}

    # 拍摄方式：标注在样本上，让运营知道「分数偏低可能是拍摄方式不同，不是判错」
    idx = load_index()
    ptype = (idx or {}).get("photo_type")
    pos = {}
    if idx and ptype is not None:
        pos = {(k.get("source_type"), str(k.get("source_key"))): i for i, k in enumerate(idx["keys"])}

    def photo_of(st, sk) -> int:
        if not pos:
            return -1
        i = pos.get((st, str(sk)))
        return int(ptype[i]) if i is not None else -1

    band_defs = [(0.90, 0.9301), (0.9299, 0.9401), (0.9399, 1.01), (0.0, 0.9001)]
    per = max(2, n // len(band_defs))
    items, seen = [], set()
    for lo, hi in band_defs:
        cand = private(
            """SELECT market_source_type, market_source_key, market_title, market_img_url,
                      market_shop_name, own_best_source_key, own_best_title AS own_title,
                      own_best_img_url, own_best_score
               FROM yingd.selection_opportunities
               WHERE owner_id=%s AND run_id=%s AND own_best_score>=%s AND own_best_score<%s
               ORDER BY RAND() LIMIT %s""",
            (user.owner_id, run, lo, hi, per * 3))
        for r in cand:
            pk = f"{r['market_source_type']}:{r['market_source_key']}|{r['own_best_source_key']}"
            if pk in judged or pk in seen:
                continue
            seen.add(pk)
            items.append({
                "pair_key": pk,
                "market_shop_name": r["market_shop_name"],
                "market_title": r["market_title"],
                "market_img_url": r["market_img_url"],
                "market_photo": photo_of(r["market_source_type"], r["market_source_key"]),
                "own_source_key": r["own_best_source_key"],
                "own_title": r["own_title"],
                "own_img_url": r["own_best_img_url"],
                "own_photo": photo_of("ods", r["own_best_source_key"]),
                "score": float(r["own_best_score"] or 0),
            })
            if len([x for x in items if lo <= x["score"] < hi]) >= per:
                break

    # 存下这批样本的结构分/纹理分，便于事后分析是哪一路判错的
    if items:
        _persist_calib_samples(user.owner_id, run, items)

    # 分数用当前索引实时算（库里存的是建样本时的旧尺度）
    idx_b = load_index()
    if idx_b is not None and items:
        Vb, kb = idx_b["vectors"], idx_b["keys"]
        pb = {(k.get("source_type"), str(k.get("source_key"))): i for i, k in enumerate(kb)}
        for x in items:
            try:
                left, right = x["pair_key"].split("|")
                t, k = left.split(":", 1)
                i, j = pb.get((t, str(k))), _right_ix(pb, right)
                if i is not None and j is not None:
                    x["score"] = round(float(Vb[i] @ Vb[j]), 4)
            except Exception:
                pass

    items.sort(key=lambda x: -x["score"])
    return {
        "run_id": run,
        "items": items,
        "judged_so_far": len(judged),
        "note": "左=市场款，右=我店款。同一个款就是同款（常见情况：同一张图换了品牌标/营销文案）。",
    }


def _persist_calib_samples(owner_id: str, run: str, items: list):
    try:
        with tx() as c, c.cursor() as cur:
            cur.executemany(
                """INSERT INTO yingd.selection_calib_pairs
                   (owner_id, pair_key, run_id, market_source_type, market_source_key,
                    market_title, market_img_url, market_shop_name, own_source_key,
                    own_title, own_img_url, score)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                   ON DUPLICATE KEY UPDATE score=VALUES(score)""",
                [(owner_id, x["pair_key"], run,
                  x["pair_key"].split(":")[0], x["pair_key"].split(":")[1].split("|")[0],
                  x["market_title"], x["market_img_url"], x["market_shop_name"],
                  x["own_source_key"], x["own_title"], x["own_img_url"], x["score"])
                 for x in items])
    except Exception as e:
        print(f"[warn] 校准样本落库失败：{e}")


def _calib_out(r: dict) -> dict:
    return {
        "pair_key": r["pair_key"],
        "market_shop_name": r.get("market_shop_name"),
        "market_title": r.get("market_title"),
        "market_img_url": r.get("market_img_url"),
        "own_source_key": r.get("own_source_key"),
        "own_title": r.get("own_title"),
        "own_img_url": r.get("own_img_url"),
        "score": float(r["score"]) if r.get("score") is not None else None,
        "verdict": r.get("verdict"),
        "judged_at": fmt_dt(r["judged_at"]) if r.get("judged_at") else None,
    }




# ============================================================================
# PENDING_CALIB_MARKER  待判定样本批量校准（109条有图未判定的老样本）
# ----------------------------------------------------------------------------
# 为什么单独做：/api/calib/batch 是从机会点实时抽新样本，而这 109 条是历史上
# 已经存了「市场图+我店图+相似分」但没人工判定的样本。它们分数覆盖 0.79-0.99，
# 正是定阈值最需要的边界区。判完立刻能用于 summary 重定阈值（已验证109条都能
# 在当前索引还原两图）。
# ============================================================================


# ============================================================================
# RETRIEVE_CALIB_MARKER  检索式校准：给一个市场款，列出最像的候选，运营点哪个对
# ----------------------------------------------------------------------------
# 运营诉求：问卷式「同款/不同款」太抽象；改成「这5个里哪个是真同款」符合肉眼习惯。
# 反馈直接写入 selection_calib_pairs（选中的 same、其余 diff），喂给经验模型训练。
# ============================================================================


# RETRAIN_MODEL_MARKER  重训经验模型（检索反馈写入后调用，让新数据生效）
@app.post("/api/calib/retrain")
def calib_retrain(user: User = Depends(current_user)):
    """用当前全部判定重训逻辑回归，反馈数据立刻进入经验模型。"""
    import subprocess, sys
    from pathlib import Path as _P
    script = _P(__file__).resolve().parent / "train_same_classifier.py"
    try:
        r = subprocess.run([sys.executable, str(script)], capture_output=True,
                           text=True, timeout=300, cwd=str(_P(__file__).resolve().parent))
        lines = [x for x in (r.stdout or "").splitlines()
                 if any(k in x for k in ("样本", "基线", "LR 5", "✓", "✗", "导出"))]
        # 模型缓存要失效，下次预测才用新模型
        try:
            import same_predict
            same_predict._model = None
            same_predict._info = None
        except Exception:
            pass
        return {"ok": r.returncode == 0, "returncode": r.returncode,
                "summary": lines[-6:], "stderr": (r.stderr or "")[-300:] if r.returncode else ""}
    except Exception as e:
        raise api_error(500, "RETRAIN_FAILED", f"重训失败：{e}")


@app.get("/api/calib/retrieve-sources")
def calib_retrieve_sources(user: User = Depends(current_user), limit: int = Query(60, ge=1, le=200)):
    """给出可校准的市场款（有图、在当前索引、未判过优先）。"""
    ensure_calib_table()
    idx = load_index()
    if idx is None:
        raise api_error(503, "INDEX_NOT_READY", "索引未就绪")
    keys = idx["keys"]
    pm = {(k.get("source_type"), str(k.get("source_key"))): i for i, k in enumerate(keys)}
    # 从机会点取市场款
    rows_ = rows("""SELECT market_source_type st, market_source_key sk,
                           MIN(market_title) title, MIN(market_img_url) img, MIN(market_shop_name) shop
                    FROM yingd.selection_opportunities
                    WHERE owner_id=%s AND run_id=(SELECT run_id FROM yingd.selection_opportunities ORDER BY id DESC LIMIT 1)
                      AND market_img_url IS NOT NULL
                    GROUP BY market_source_type, market_source_key LIMIT %s""", (user.owner_id, limit))
    judged = {str(r["pair_key"]).split("|")[0] for r in private(
        "SELECT pair_key FROM yingd.selection_calib_pairs WHERE owner_id=%s AND verdict IS NOT NULL",
        (user.owner_id,))}
    out = []
    for r in rows_:
        st, sk = r["st"], str(r["sk"])
        pfx = f"{st}:{sk}"
        if (st, sk) not in pm:
            continue
        out.append({"source_type": st, "source_key": sk, "title": r["title"],
                    "shop": r["shop"],
                    "img_url": enc_img_url(r["img"]) if r["img"] else "",
                    "judged": pfx in judged})
    out.sort(key=lambda x: (x["judged"], x["source_type"]))
    return {"items": out, "total": len(out),
            "note": "未判过的排前面；点一个款看它的最像候选"}


_SHOP_MAP_CACHE = {"ver": None, "data": {}}


def index_shop_map() -> dict:
    """索引里的 (source_type, source_key) -> 店铺名。

    运营 2026-12-14：点图放大后，标题下面要能看出这个候选属于哪个店铺，
    否则我店有猫人/古今/欧迪芬几个店，判断「是不是已有」时会认错店。
    """
    idx = load_index()
    if idx is None:
        return {}
    ver = idx["meta"].get("version")
    if _SHOP_MAP_CACHE["ver"] == ver and _SHOP_MAP_CACHE["data"]:
        return _SHOP_MAP_CACHE["data"]
    m = {(k.get("source_type"), str(k.get("source_key"))): k.get("shop_name")
         for k in idx["keys"] if k.get("shop_name")}
    _SHOP_MAP_CACHE.update({"ver": ver, "data": m})
    return m


_JST_MULTI = {"at": 0.0, "data": None}


def jst_multi_index():
    """聚水潭「一款多图」向量，返回 (矩阵, [(款号, 图片URL), ...]) 或 (None, None)。

    竞店一个款只有一张图，聚水潭同一个款常有多张（不同颜色/角度）。只拿主图
    去比，颜色不对就掉分，同款也找不到。所以把这批额外图片单独编码成一份
    小索引（build_jst_multi.py 产出），比对时取这个款的最高分。
    """
    import numpy as np   # server.py 里 numpy 一直是函数内导入，这里同理
    path = os.path.join(INDEX_DIR, "jst_multi.npz")
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return None, None
    if _JST_MULTI["data"] is not None and _JST_MULTI["at"] == mtime:
        return _JST_MULTI["data"]
    try:
        d = np.load(path, allow_pickle=True)
        V = d["vectors"].astype("float32")
        keys = [tuple(k) for k in d["keys"].tolist()]
        _JST_MULTI.update({"at": mtime, "data": (V, keys)})
        return V, keys
    except Exception:
        return None, None


def jst_multi_best(q) -> dict:
    """每个聚水潭款在所有图片上的最高分 -> {款号: (分, 图URL)}。"""
    V, keys = jst_multi_index()
    if V is None or not keys:
        return {}
    sims = (V @ q).astype("float64")
    best: dict[str, tuple[float, str]] = {}
    for n, (style, url) in enumerate(keys):
        s = float(sims[n])
        cur = best.get(style)
        if cur is None or s > cur[0]:
            best[style] = (s, url)
    return best


@app.post("/api/calib/retrieve")
def calib_retrieve(body: SearchBody, user: User = Depends(current_user)):
    """给定款 → 返回我店 Top5 + 聚水潭 Top5（带图带分），供运营点选真同款。"""
    idx = load_index()
    if idx is None:
        raise api_error(503, "INDEX_NOT_READY", "索引未就绪")
    keys = idx["keys"]
    pm = {(k.get("source_type"), str(k.get("source_key"))): i for i, k in enumerate(keys)}
    pos = pm.get((body.query.source_type, str(body.query.source_key)))
    if pos is None:
        raise api_error(409, "NOT_IN_INDEX", "该款不在当前索引")
    V = idx["vectors"]
    q = V[pos]
    sims = (V @ q).astype("float64")   # 与建库同尺度（已 L2 归一化）
    out = {}
    _mV, _mK = jst_multi_index()
    JST_MULTI_N: dict[str, int] = {}
    for _style, _ in (_mK or []):
        JST_MULTI_N[str(_style)] = JST_MULTI_N.get(str(_style), 0) + 1
    for tag, st in (("own", "ods"), ("jst", "jst")):
        cand = [i for i, k in enumerate(keys) if k.get("source_type") == st and i != pos]
        # 聚水潭分级池：低质图扣分
        if st == "jst":
            try:
                from jst_pool import load_pools
                ji = np.array(cand, dtype=np.int64)
                clear_idx, fb = load_pools(ji, keys)
                if fb is not None:
                    clear_set = set(clear_idx.tolist())
                    low = np.array([p for p in range(len(ji)) if ji[p] not in clear_set], dtype=np.int64)
                    sims[ji[low]] -= 0.02
            except Exception:
                pass
            # 多图最佳分（2026-12-14 运营要求）：这个款的其他图片（不同颜色/
            # 不同角度）只要有一张更像我，就用那张的分。竞店一个款只有一张图，
            # 聚水潭常有多张，只比主图会因为颜色不对而漏掉真同款。
            try:
                mb = jst_multi_best(q)
                for i in cand:
                    hit = mb.get(str(keys[i].get("style_code") or ""))
                    if hit and hit[0] > float(sims[i]):
                        sims[i] = hit[0]
            except Exception:
                pass
        top = sorted(cand, key=lambda i: -float(sims[i]))[:5]
        out[tag] = [{"source_type": st, "source_key": str(keys[i].get("source_key")),
                     "style_code": keys[i].get("style_code"), "title": keys[i].get("item_name"),
                     "img_url": enc_img_url(keys[i].get("img_url")) if keys[i].get("img_url") else "",
                     "extra_n": JST_MULTI_N.get(str(keys[i].get("style_code") or ""), 0),
                     "score": round(float(sims[i] + (0.02 if st == "jst" else 0)), 4)}
                    for i in top]
    # ---- global + patch 融合（2026-12-15，离线 400 对 LR 拟合，5 折 OOF 0.829）----
    # 只在这个交互式检索里算（每次就 11 张图）；扫描路径不动。
    # 失败/缺图会自动跳过，退回原来的全局分。
    try:
        import patch_match as PM
        q_url = keys[pos].get("img_url") or ""
        q_tok = PM.tokens_from_bytes(PM.fetch_image(q_url) or b"")
        if q_tok is not None:
            for tag in ("own", "jst"):
                for x in out[tag]:
                    url = x.get("img_url") or ""
                    tok = PM._TOK_CACHE.get(url)
                    if tok is None:
                        b = PM.fetch_image(url)
                        tok = PM.tokens_from_bytes(b) if b else None
                        PM._TOK_CACHE[url] = tok
                    if tok is None:
                        continue
                    pr = PM.mutual_ratio(q_tok, tok)
                    x["patch"] = round(pr, 4)
                    x["fused"] = round(PM.fuse(float(x["score"]), pr), 4)
                out[tag].sort(key=lambda z: -(z.get("fused") if z.get("fused") is not None else z["score"]))
    except Exception as e:
        print(f"[warn] patch 融合跳过：{type(e).__name__} {e}")

    return {"query": {"source_type": body.query.source_type, "source_key": body.query.source_key},
            "own": out["own"], "jst": out["jst"],
            "note": "点「是同款」写入 same，其余候选自动记 diff，供经验模型学习"}




class RetrieveJudgeBody(Strict):
    query_source_type: str
    query_source_key: str
    picked_source_type: str
    picked_source_key: str
    picked_score: float
    candidates: Optional[list] = None   # 整组Top5：[{source_type,source_key,score},...]，用于写负样本


@app.post("/api/calib/retrieve-judge")
def calib_retrieve_judge(body: RetrieveJudgeBody, user: User = Depends(current_user)):
    """运营点选「这个对」：选中的写 same，其余 Top5 写 diff（一条反馈变多条训练数据）。"""
    ensure_calib_table()
    idx = load_index()
    ver = (idx or {}).get("meta", {}).get("version")
    pm = {(k.get("source_type"), str(k.get("source_key"))): k for k in (idx or {}).get("keys", [])}
    qk = pm.get((body.query_source_type, str(body.query_source_key)), {})
    picked = pm.get((body.picked_source_type, str(body.picked_source_key)), {})
    pair_key = f"{body.query_source_type}:{body.query_source_key}|{body.picked_source_key}"
    # 运营 2026-12-11 要求改回单一判定：一次只记选中的这一对。
    # 之前把 Top5 里没选的自动判 diff，运营反馈「没选的不等于不同款，只是排序低」，
    # 批量写负样本会让模型误解。所以这里只写 1 条 same，不碰其他候选。
    writes = [(pair_key, "same", body.picked_score,
               qk.get("item_name"), picked.get("item_name"), qk.get("img_url"), picked.get("img_url"))]
    with tx() as c, c.cursor() as cur:
        cur.executemany("""INSERT INTO yingd.selection_calib_pairs
                             (owner_id, pair_key, verdict, note, tag, index_version,
                              score_at_judge, score, market_title, own_title, market_img_url, own_img_url,
                              judged_at, updated_at)
                           VALUES (%s,%s,%s,%s,'retrieve',%s,%s,%s,%s,%s,%s,%s,NOW(),NOW())
                           ON DUPLICATE KEY UPDATE verdict=VALUES(verdict), tag='retrieve',
                             index_version=VALUES(index_version), score_at_judge=VALUES(score_at_judge),
                             judged_at=NOW(), updated_at=NOW()""",
                        [(user.owner_id, pk, vd, "检索式校准", ver, sc, sc, mt, ot, mi, oi)
                         for pk, vd, sc, mt, ot, mi, oi in writes])
    log_action(user, "status", "calib", pair_key, to_value=f"same+diff×{len(writes)-1}(retrieve)")
    return {"ok": True, "pair_key": pair_key, "wrote": len(writes),
            "note": "1条同款 + %d条不同款已进训练数据，重训后经验模型生效" % (len(writes)-1)}


@app.get("/api/system/data-dates")
def system_data_dates(user: User = Depends(current_user)):
    """各数据源最新一次取数的日期，给使用说明页展示。"""
    out = {}
    def one(key, sql, args=()):
        try:
            v = scalar(sql, args)
            out[key] = str(v)[:10] if v is not None else None
        except Exception:
            out[key] = None
    one("rank", "SELECT MAX(stat_date) AS d FROM yingd.sc_market_rank")
    one("search", "SELECT MAX(stat_date) AS d FROM yingd.tb_jingdian_xinpin")
    one("jst_modified", "SELECT MAX(modified) AS d FROM wanpan.jst_dwd_mall_item")
    one("scan", "SELECT MAX(created_at) AS d FROM yingd.selection_opportunities")
    idx = load_index()
    out["index_version"] = (idx or {}).get("meta", {}).get("version")
    return out



def _right_ix(pm, right):
    """pair_key 右半边 → 索引行号。

    右半边两种写法：
      - 我店款：直接是 ods 的 source_key
      - 聚水潭款：'jst:<style_code>'（2026-12-15 新增，市场 × 聚水潭校准）
    """
    r = str(right)
    if ":" in r:
        rt, rk = r.split(":", 1)
        return pm.get((rt, rk))
    return pm.get(("ods", r))


@app.get("/api/calib/pending")
def calib_pending(
    user: User = Depends(current_user),
    only_unjudged: bool = True,
    include_stale: bool = True,
    limit: int = Query(200, ge=1, le=500),
):
    """待判的一对一对。

    换模型（DINOv2→DINOv3）后有一个坑：旧判定按版本隔离，阈值不算它们，
    但它们的 pair_key 还是「已判」，于是这里永远返回 0 条——校准直接卡死。
    所以 include_stale=True 时，会把「旧版本判过的」也放进待判列表，
    并按当前索引实时重算分数，让运营在新模型下重判一遍。
    """
    ensure_calib_table()
    idx0 = load_index()
    cur_ver = (idx0 or {}).get("meta", {}).get("version")
    where = ["owner_id=%s", "market_img_url IS NOT NULL", "own_img_url IS NOT NULL"]
    args = [user.owner_id]
    if only_unjudged:
        if include_stale and cur_ver:
            where.append("(verdict IS NULL OR (index_version IS NOT NULL AND index_version <> %s))")
            args.append(cur_ver)
        else:
            where.append("verdict IS NULL")
    w = " AND ".join(where)
    data = private(
        f"""SELECT id, pair_key, market_title, own_title, market_shop_name,
                   market_img_url, own_img_url, score, verdict, index_version, tag,
                   judged_at
            FROM yingd.selection_calib_pairs
            WHERE {w}
            ORDER BY score DESC LIMIT %s""", args + [limit])
    out = []
    for r in data:
        x = row_out(r)
        x["kind"] = "jst" if "|jst:" in str(r.get("pair_key") or "") else "own"
        # 图片 URL 统一编码（聚水潭/中文 query）
        for k in ("market_img_url", "own_img_url"):
            if x.get(k):
                x[k] = enc_img_url(x[k])
        out.append(x)
    # 分数用当前索引实时算：库里存的 score 是建这一对时的模型算的，换模型后
    # 尺度完全不同，直接显示会让运营拿旧分数判新模型。
    if idx0 is not None and out:
        V, keys = idx0["vectors"], idx0["keys"]
        pm = {(k.get("source_type"), str(k.get("source_key"))): n
              for n, k in enumerate(keys)}
        for x in out:
            try:
                left, right = str(x["pair_key"]).split("|")
                t, k = left.split(":", 1)
                i, j = pm.get((t, str(k))), _right_ix(pm, right)
                if i is not None and j is not None:
                    x["score"] = round(float(V[i] @ V[j]), 4)
            except Exception:
                pass
        out.sort(key=lambda x: -(x.get("score") or 0))

    judged_n = scalar(
        """SELECT COUNT(*) AS c FROM yingd.selection_calib_pairs
           WHERE owner_id=%s AND verdict IS NOT NULL AND market_img_url IS NOT NULL""",
        (user.owner_id,)) or 0
    pending_n = scalar(
        """SELECT COUNT(*) AS c FROM yingd.selection_calib_pairs
           WHERE owner_id=%s AND verdict IS NULL AND market_img_url IS NOT NULL""",
        (user.owner_id,)) or 0
    stale_n = 0
    if cur_ver:
        stale_n = scalar(
            """SELECT COUNT(*) AS c FROM yingd.selection_calib_pairs
               WHERE owner_id=%s AND verdict IS NOT NULL AND market_img_url IS NOT NULL
                 AND index_version IS NOT NULL AND index_version <> %s""",
            (user.owner_id, cur_ver)) or 0
    stale_in_list = sum(1 for x in out if x.get("verdict"))
    return {"items": out, "total": len(out), "judged": judged_n, "pending": pending_n,
            "current_version": cur_ver, "stale_judged": stale_n, "stale_in_list": stale_in_list,
            "note": "按分数降序；判定后进入 summary 重定阈值。分数已按当前模型实时重算"}


@app.post("/api/calib/seed-jst")
def calib_seed_jst(user: User = Depends(current_user),
                   limit: int = Query(300, ge=1, le=1000),
                   per_opp: int = Query(3, ge=1, le=5)):
    """把最新一轮机会点里的「聚水潭可做款」生成待判对：市场款 × 聚水潭款。

    运营 2026-12-15 要求：同款校准里也要能判聚水潭，补「市场×聚水潭」的标注。
    pair_key 格式：<市场 st>:<市场 sk>|jst:<style_code>
    """
    ensure_calib_table()
    run_id = scalar("SELECT run_id FROM yingd.selection_opportunities WHERE owner_id=%s "
                    "ORDER BY id DESC LIMIT 1", (user.owner_id,))
    if not run_id:
        return {"created": 0, "pending_jst": 0, "note": "还没扫描过"}
    data = private(
        """SELECT market_source_type st, market_source_key sk, market_title,
                  market_img_url, market_shop_name, jst_top_json
           FROM yingd.selection_opportunities
           WHERE owner_id=%s AND run_id=%s AND jst_top_json IS NOT NULL
             AND jst_top_json <> '' AND jst_top_json <> '[]'
           ORDER BY id DESC LIMIT %s""", (user.owner_id, run_id, limit))
    created = 0
    with tx() as c, c.cursor() as cur:
        for r in data:
            top = r.get("jst_top_json")
            try:
                top = jparse_safe(top) if isinstance(top, str) else (top or [])
            except Exception:
                continue
            if not top:
                continue
            for t in top[:per_opp]:
                style = t.get("style_code")
                if not style:
                    continue
                pk = f"{r['st']}:{r['sk']}|jst:{style}"
                try:
                    cur.execute(
                        """INSERT IGNORE INTO yingd.selection_calib_pairs
                           (owner_id, pair_key, run_id, market_source_type, market_source_key,
                            market_title, market_img_url, market_shop_name,
                            own_source_key, own_title, own_img_url, score)
                           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                        (user.owner_id, pk, run_id, r["st"], str(r["sk"]), r.get("market_title"),
                         r.get("market_img_url"), r.get("market_shop_name"),
                         style, style, t.get("img_url"), t.get("score")))
                    created += cur.rowcount
                except Exception:
                    continue
    pending_jst = scalar(
        """SELECT COUNT(*) c FROM yingd.selection_calib_pairs
           WHERE owner_id=%s AND verdict IS NULL AND pair_key LIKE '%%|jst:%%'""",
        (user.owner_id,)) or 0
    return {"created": int(created), "pending_jst": int(pending_jst),
            "note": "已生成市场×聚水潭待判对，去「同款校准」继续判"}


@app.post("/api/calib/seed-market")
def calib_seed_market(user: User = Depends(current_user),
                      limit: int = Query(300, ge=1, le=1000),
                      per_opp: int = Query(3, ge=1, le=5)):
    """生成「市场(榜单/竞店新品) × 我店」待判对：每个市场款取我店最像的前 per_opp 个。

    运营 2026-12-15：竞店爆款少一些，多用榜单/竞店新品，我店多拉几个候选——
    我店可能有多个款都相似，这样能找到更多规律。
    """
    ensure_calib_table()
    idx = load_index()
    if idx is None:
        raise api_error(503, "INDEX_NOT_READY", "索引未就绪")
    run_id = scalar("SELECT run_id FROM yingd.selection_opportunities WHERE owner_id=%s "
                    "ORDER BY id DESC LIMIT 1", (user.owner_id,))
    if not run_id:
        return {"created": 0, "pending_market": 0, "note": "还没扫描过"}
    import numpy as np
    V, keys = idx["vectors"], idx["keys"]
    pm = {(k.get("source_type"), str(k.get("source_key"))): n for n, k in enumerate(keys)}
    own_shops = [str(x).strip() for x in (CFG["opportunity"].get("own_shops") or []) if str(x).strip()]
    ods_idx = np.array([n for n, k in enumerate(keys)
                        if k.get("source_type") == "ods"
                        and (not own_shops or k.get("shop_name") in own_shops)], dtype=np.int64)
    if ods_idx.size == 0:
        return {"created": 0, "pending_market": 0, "note": "我店池为空"}

    data = private(
        """SELECT market_source_type st, market_source_key sk, market_title,
                  market_img_url, market_shop_name
           FROM yingd.selection_opportunities
           WHERE owner_id=%s AND run_id=%s AND market_source_type IN ('rank','search')
           ORDER BY id DESC LIMIT %s""", (user.owner_id, run_id, limit))
    existing = {str(r["pair_key"]) for r in private(
        "SELECT pair_key FROM yingd.selection_calib_pairs WHERE owner_id=%s", (user.owner_id,))}

    created = 0
    with tx() as c, c.cursor() as cur:
        for r in data:
            i = pm.get((r["st"], str(r["sk"])))
            if i is None:
                continue
            sims = zone_scores(V[i:i + 1], V[ods_idx], idx).ravel()
            top = np.argsort(-sims)[:per_opp]
            for t in top:
                oi = int(ods_idx[int(t)])
                ok = keys[oi]
                pk = f"{r['st']}:{r['sk']}|{ok.get('source_key')}"
                if pk in existing:
                    continue
                try:
                    cur.execute(
                        """INSERT IGNORE INTO yingd.selection_calib_pairs
                           (owner_id, pair_key, run_id, market_source_type, market_source_key,
                            market_title, market_img_url, market_shop_name,
                            own_source_key, own_title, own_img_url, score)
                           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                        (user.owner_id, pk, run_id, r["st"], str(r["sk"]), r.get("market_title"),
                         r.get("market_img_url"), r.get("market_shop_name"),
                         str(ok.get("source_key")), ok.get("item_name"), ok.get("img_url"),
                         round(float(sims[int(t)]), 4)))
                    created += int(cur.rowcount or 0)
                except Exception:
                    continue
                if created >= limit:
                    break
            if created >= limit:
                break
    pending_market = scalar(
        """SELECT COUNT(*) c FROM yingd.selection_calib_pairs
           WHERE owner_id=%s AND verdict IS NULL
             AND (pair_key LIKE 'rank:%%' OR pair_key LIKE 'search:%%')""",
        (user.owner_id,)) or 0
    return {"created": int(created), "pending_market": int(pending_market),
            "note": "已生成榜单/竞店新品 × 我店待判对（每款多个我店候选）"}


@app.post("/api/calib/seed-comp")
def calib_seed_comp(user: User = Depends(current_user),
                    limit: int = Query(200, ge=1, le=1000)):
    """生成「竞店爆款 × 我店」待判对：拿 comp 图去和我店全池比，取最像的配对。

    运营 2026-12-15：竞店爆款不再进市场池，但它的图还有用——多和我们店内的图比，
    多找我们店里的同款，放进校准里先判一部分（判定进训练集，帮模型多找规律）。
    """
    ensure_calib_table()
    idx = load_index()
    if idx is None:
        raise api_error(503, "INDEX_NOT_READY", "索引未就绪")
    import numpy as np
    V, keys = idx["vectors"], idx["keys"]
    comp_idx = np.array([n for n, k in enumerate(keys) if k.get("source_type") == "comp"], dtype=np.int64)
    own_shops = [str(x).strip() for x in (CFG["opportunity"].get("own_shops") or []) if str(x).strip()]
    ods_idx = np.array([n for n, k in enumerate(keys)
                        if k.get("source_type") == "ods"
                        and (not own_shops or k.get("shop_name") in own_shops)], dtype=np.int64)
    if comp_idx.size == 0 or ods_idx.size == 0:
        return {"created": 0, "pending_comp": 0, "note": "索引里没有 comp 或我店款"}

    S = zone_scores(V[comp_idx], V[ods_idx], idx)
    top1 = np.argmax(S, axis=1)

    # 已存在于校准表的 pair_key 跳过（含已判和待判）
    existing = set()
    for r in private("SELECT pair_key FROM yingd.selection_calib_pairs WHERE owner_id=%s",
                     (user.owner_id,)):
        existing.add(str(r["pair_key"]))

    cand = []
    for ci in range(comp_idx.size):
        oi = int(top1[ci])
        ck = keys[int(comp_idx[ci])]
        ok = keys[int(ods_idx[oi])]
        pk = f"comp:{ck.get('source_key')}|{ok.get('source_key')}"
        if pk in existing:
            continue
        cand.append((float(S[ci, oi]), pk, ck, ok))
        if len(cand) >= limit * 3:
            break
    cand.sort(key=lambda x: -x[0])
    cand = cand[:limit]

    created = 0
    with tx() as c, c.cursor() as cur:
        for sc, pk, ck, ok in cand:
            try:
                cur.execute(
                    """INSERT IGNORE INTO yingd.selection_calib_pairs
                       (owner_id, pair_key, market_source_type, market_source_key,
                        market_title, market_img_url, market_shop_name,
                        own_source_key, own_title, own_img_url, score)
                       VALUES (%s,%s,'comp',%s,%s,%s,%s,%s,%s,%s,%s)""",
                    (user.owner_id, pk, str(ck.get("source_key")), ck.get("item_name"),
                     ck.get("img_url"), ck.get("shop_name"), str(ok.get("source_key")),
                     ok.get("item_name"), ok.get("img_url"), round(sc, 4)))
                created += int(cur.rowcount or 0)
            except Exception:
                continue
    pending_comp = scalar(
        """SELECT COUNT(*) c FROM yingd.selection_calib_pairs
           WHERE owner_id=%s AND verdict IS NULL AND pair_key LIKE 'comp:%%'""",
        (user.owner_id,)) or 0
    return {"created": int(created), "pending_comp": int(pending_comp),
            "note": "已生成竞店爆款 × 我店的待判对，去「同款校准」判"}


@app.post("/api/calib/judge")
def calib_judge(body: CalibJudgeBody, user: User = Depends(current_user)):
    """写入/修改判定。

    必须记录「判定时的索引版本」和「判定时页面显示的分数」——
    2026-12-08 踩过坑：换模型后旧判定的分数尺度完全变了，
    直接拿来算阈值会得出反向结论（当时算出 0.87，实际应该是 0.94）。
    带上版本号之后，summary 只统计当前版本的判定，旧数据自动排除。
    """
    ensure_calib_table()
    if body.verdict not in ("same", "diff", ""):
        raise api_error(422, "BAD_VERDICT", "verdict 只能是 same / diff / 空")

    # 取当前索引版本 + 这一对在当前的分数
    ver, cur_score = None, None
    idx = load_index()
    if idx is not None:
        ver = idx["meta"].get("version")
        try:
            left, right = body.pair_key.split("|")
            t, k = left.split(":", 1)
            pm = {(x.get("source_type"), str(x.get("source_key"))): n for n, x in enumerate(idx["keys"])}
            i, j = pm.get((t, str(k))), _right_ix(pm, right)
            if i is not None and j is not None:
                cur_score = round(float(idx["vectors"][i] @ idx["vectors"][j]), 4)
        except Exception:
            pass

    with tx() as c, c.cursor() as cur:
        if body.verdict == "":
            cur.execute("""UPDATE yingd.selection_calib_pairs
                           SET verdict=NULL, note=%s, judged_at=NULL, updated_at=NOW()
                           WHERE owner_id=%s AND pair_key=%s""",
                        (body.note, user.owner_id, body.pair_key))
        else:
            cur.execute("""INSERT INTO yingd.selection_calib_pairs
                             (owner_id, pair_key, verdict, note, tag, index_version,
                              score_at_judge, score, judged_at, updated_at)
                           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,NOW(),NOW())
                           ON DUPLICATE KEY UPDATE verdict=VALUES(verdict), note=VALUES(note),
                             tag=VALUES(tag), index_version=VALUES(index_version),
                             score_at_judge=VALUES(score_at_judge), score=VALUES(score),
                             judged_at=NOW(), updated_at=NOW()""",
                        (user.owner_id, body.pair_key, body.verdict, body.note, body.tag,
                         ver, cur_score, cur_score))
    # 双轨制后（2026-12-12）：判定必须同时写「人工覆盖表」，否则白点——
    # 实际做同款决定的是投影裁判，只有覆盖表优先级比它高。
    # 格式：pair_key = "source_type:source_key|own_key"
    try:
        # 聚水潭对（|jst:...）的判定只进训练集，不写「我店有没有」的覆盖表，
        # 否则会把「我店空白」错改成别的结论（2026-12-15 加 jst 校准时防住）
        if "|jst:" in str(body.pair_key):
            raise RuntimeError("skip verdict override for jst pair")
        left = str(body.pair_key).split("|")[0]
        vt, vk = left.split(":", 1)
        _own_k = body.pair_key.split("|", 1)[1] if "|" in body.pair_key else None
        if _own_k and _own_k.startswith("jst:"):
            _own_k = None
        _pr = one("""SELECT market_shop_name, market_title FROM yingd.selection_calib_pairs
                     WHERE owner_id=%s AND pair_key=%s""", (user.owner_id, body.pair_key))
        _ik = market_identity_key(vt, (_pr or {}).get("market_shop_name"), (_pr or {}).get("market_title"))
        if body.verdict == "":
            run("""DELETE FROM yingd.selection_opportunity_verdicts
                   WHERE owner_id=%s AND ((source_type=%s AND source_key=%s) OR identity_key=%s)""",
                (user.owner_id, vt, vk, _ik))
        else:
            run("""INSERT INTO yingd.selection_opportunity_verdicts
                     (owner_id, source_type, source_key, verdict, note,
                      identity_key, model_version, own_source_key, judged_score)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
                   ON DUPLICATE KEY UPDATE verdict=VALUES(verdict), note=VALUES(note),
                     identity_key=VALUES(identity_key), model_version=VALUES(model_version),
                     own_source_key=VALUES(own_source_key), judged_score=VALUES(judged_score)""",
                (user.owner_id, vt, vk, body.verdict, "同款校准", _ik, ver, _own_k, cur_score))
    except Exception:
        pass  # 覆盖表写失败不影响训练数据写入
    log_action(user, "status", "calib", body.pair_key, to_value=body.verdict)
    return {"ok": True, "verdict": body.verdict, "index_version": ver, "score": cur_score,
            "note": "已写入训练数据并覆盖当前判定，下次扫描生效"}


@app.get("/api/calib/judged")
def calib_judged(
    user: User = Depends(current_user),
    limit: int = Query(200, ge=1, le=1000),
    verdict: Optional[str] = None,
    include_legacy: bool = True,
):
    """已判列表：回看、改判、按标签分析。

    运营 2026-12-08 要求「校准的数据我想再次维护到里面，因为可能是你前面判断不准确」——
    判定不是一次性的，算法改了、图看错了都要能回头改。
    这里同时给出「判定时的分数」和「当前索引下的分数」，两者不一致就说明期间换过模型。
    """
    ensure_calib_table()
    idx = load_index()
    cur_ver = (idx or {}).get("meta", {}).get("version")
    where, args = ["owner_id=%s", "verdict IS NOT NULL"], [user.owner_id]
    if verdict:
        where.append("verdict=%s"); args.append(verdict)
    if not include_legacy:
        where.append("(index_version = %s OR index_version IS NULL)"); args.append(cur_ver)
    data = private(
        f"""SELECT pair_key, verdict, tag, note, index_version, score_at_judge,
                   judged_at, market_title, own_title, market_img_url, own_img_url,
                   market_shop_name
            FROM yingd.selection_calib_pairs
            WHERE {' AND '.join(where)}
            ORDER BY judged_at DESC, id DESC LIMIT %s""", args + [limit])

    pos = {}
    if idx is not None:
        pos = {(k.get("source_type"), str(k.get("source_key"))): n
               for n, k in enumerate(idx["keys"])}
    out = []
    for r in data:
        cur = None
        try:
            left, right = str(r["pair_key"]).split("|")
            t, k = left.split(":", 1)
            i, j = pos.get((t, str(k))), _right_ix(pos, right)
            if i is not None and j is not None:
                cur = round(float(idx["vectors"][i] @ idx["vectors"][j]), 4)
        except Exception:
            pass
        out.append({
            "pair_key": r["pair_key"], "verdict": r["verdict"],
            "tag": r.get("tag"), "note": r.get("note"),
            "index_version": r.get("index_version"),
            "score_at_judge": float(r["score_at_judge"]) if r.get("score_at_judge") is not None else None,
            "score_now": cur,
            "stale": bool(r.get("index_version") and cur_ver and r["index_version"] != cur_ver),
            "judged_at": fmt_dt(r["judged_at"]) if r.get("judged_at") else None,
            "market_title": r.get("market_title"), "market_img_url": r.get("market_img_url"),
            "market_shop_name": r.get("market_shop_name"),
            "own_title": r.get("own_title"), "own_img_url": r.get("own_img_url"),
        })
    return {"items": out, "total": len(out), "current_version": cur_ver,
            "stale_count": sum(1 for x in out if x["stale"])}


@app.get("/api/calib/summary")
def calib_summary(user: User = Depends(current_user)):
    """按运营的判定反推阈值。

    这是整套阈值的唯一可信来源：算法自己判完再自己抽验，等于自证。
    运营判过的每一条都是「真值」，用它扫一遍候选阈值，看哪个切点准确率最高。
    """
    ensure_calib_table()
    # 分数必须用「当前索引」实时算，不能读库里存的 score ——
    # 换模型（CLIP→DINOv2）之后，旧 score 是另一个尺度的，直接拿来定阈值会全错。
    # 只统计「当前索引版本」的判定。旧版本的判定分数尺度不同，混进来会把阈值算反
    # （2026-12-08 实际踩过：legacy 样本算出 0.87，当前尺度应该是 0.94）。
    cur_idx0 = load_index()
    cur_ver = (cur_idx0 or {}).get("meta", {}).get("version")
    data = private(
        """SELECT pair_key, verdict FROM yingd.selection_calib_pairs
           WHERE owner_id=%s AND verdict IS NOT NULL
             AND (index_version = %s OR index_version IS NULL)""",
        (user.owner_id, cur_ver))
    legacy_n = scalar(
        """SELECT COUNT(*) AS c FROM yingd.selection_calib_pairs
           WHERE owner_id=%s AND verdict IS NOT NULL
             AND index_version IS NOT NULL AND index_version <> %s""",
        (user.owner_id, cur_ver)) or 0
    idx = load_index()
    if idx is None or not data:
        return {"judged": 0, "same": 0, "diff": 0, "current_threshold": 0,
                "current": None, "suggested_threshold": 0, "suggested": None,
                "curve": [], "note": "还没有判定样本或索引未就绪"}
    V, keys = idx["vectors"], idx["keys"]
    pos = {(k.get("source_type"), str(k.get("source_key"))): i for i, k in enumerate(keys)}
    scored = []
    for r in data:
        try:
            left, right = str(r["pair_key"]).split("|")
            t, k = left.split(":", 1)
            i, j = pos.get((t, str(k))), _right_ix(pos, right)
            if i is None or j is None:
                continue
            scored.append({"score": float(V[i] @ V[j]), "verdict": r["verdict"]})
        except Exception:
            continue
    data = scored
    n_same = sum(1 for r in data if r["verdict"] == "same")
    n_diff = len(data) - n_same

    curve = []
    for t in np_arange(0.84, 0.98, 0.005):
        tp = sum(1 for r in data if r["verdict"] == "same" and r["score"] >= t)
        fp = sum(1 for r in data if r["verdict"] != "same" and r["score"] >= t)
        acc = (tp + (n_diff - fp)) / len(data) if data else 0
        prec = tp / (tp + fp) if (tp + fp) else 0
        rec = tp / n_same if n_same else 0
        curve.append({"threshold": round(float(t), 3), "accuracy": round(acc, 4),
                      "precision": round(prec, 4), "recall": round(rec, 4),
                      "tp": tp, "fp": fp})
    best = max(curve, key=lambda x: (x["accuracy"], x["recall"])) if curve else None

    cur_thr = float(CFG["opportunity"]["same_threshold"])
    cur = next((c for c in curve if abs(c["threshold"] - round(cur_thr, 3)) < 1e-6), None)

    return {
        "judged": len(data), "same": n_same, "diff": n_diff,
        "index_version": cur_ver,
        "legacy_excluded": int(legacy_n),
        "current_threshold": cur_thr,
        "current": cur,
        "suggested_threshold": (best["threshold"] if best else cur_thr),
        "suggested": best,
        "curve": curve,
        "note": "accuracy 是「按这个阈值判，和你的判定一致的比例」；precision 是判成同款的里有多少真是同款",
    }


def np_arange(a: float, b: float, step: float) -> list:
    out, x = [], a
    while x < b + 1e-9:
        out.append(round(x, 4))
        x += step
    return out


def _score_bands(owner_id: str, run_id: str, total: int) -> list:
    """分数分段条数，用来告诉运营「看到第几条可以停」。

    分段按运营判定后的可信度划：
        0.935+      他判的 8 条全对
        0.90-0.935  同款和同品类仿款混在一起
        0.88-0.90   基本是不同款
        <0.88       完全不同
    """
    edges = [1.01, 0.935, 0.90, 0.88, 0.86, 0.0]
    labels = ["0.935+", "0.90–0.935", "0.88–0.90", "0.86–0.88", "<0.86"]
    out = []
    for i in range(len(edges) - 1):
        hi, lo = edges[i], edges[i + 1]
        c = scalar(
            """SELECT COUNT(*) AS c FROM yingd.selection_opportunities
               WHERE owner_id=%s AND run_id=%s AND COALESCE(own_best_score,0)>=%s
                 AND COALESCE(own_best_score,0)<%s""",
            (owner_id, run_id, lo, hi)) or 0
        out.append({"label": labels[i], "lo": lo, "hi": hi if hi < 1.01 else 1.0,
                    "count": int(c),
                    "ratio": round(int(c) / max(1, total), 4)})
    return out




# ============================================================================
# RANK_DIFF_API_MARKER  生意参谋近7天差异池
# ----------------------------------------------------------------------------
# 为什么需要：生意参谋每期抓的是类目 Top300 快照，商品 item_id 是加密串、
# 每次采集都变（实测同一商品两期 item_id 不同）。如果用 item_id 判断"新增"
# 会得出"整期都是新增"的错结论。所以用标题归一化做商品唯一标识。
# 口径：只保留"上期没有、本期新出现"的；剔除支付买家数 1-6 个的噪音。
# ============================================================================

import re as _re_diff


def norm_title(t) -> str:
    """标题归一化：只留中英文数字，去掉符号/空格/大小写差异。"""
    return _re_diff.sub(r"[^0-9A-Za-z\u4e00-\u9fa5]", "", str(t or "")).lower()


@app.post("/api/rank-diff/snapshot")
def rank_diff_snapshot(user: User = Depends(current_user)):
    """把生意参谋最新一期与上期对比，写入差异池（幂等，按 owner+标题+本期日期去重）。"""
    bra = bra_like()
    dates = [d["stat_date"] for d in rows(
        "SELECT DISTINCT stat_date FROM yingd.sc_market_rank ORDER BY stat_date")]
    if len(dates) < 2:
        raise api_error(409, "NOT_ENOUGH_DATES",
                        "生意参谋至少需要两期快照才能算差异（当前 "
                        f"{len(dates)} 期：{[str(d) for d in dates]}）")
    cur_d, prev_d = dates[-1], dates[-2]

    # 只取文胸类目；每期同一标题取支付买家数最大的那条为代表
    def load(date):
        out = {}
        for r in rows(
            """SELECT item_title, shop_name, img_url, item_url, pay_buyers,
                      pay_buyers_raw, rank_no
               FROM yingd.sc_market_rank
               WHERE stat_date=%s AND category_name LIKE %s""", (date, bra)):
            k = norm_title(r["item_title"])
            if not k:
                continue
            old = out.get(k)
            if old is None or int(r["pay_buyers"] or 0) > int(old["pay_buyers"] or 0):
                out[k] = r
        return out

    cur_map, prev_map = load(cur_d), load(prev_d)
    new_keys = set(cur_map) - set(prev_map)
    back_keys = set(prev_map) & set(cur_map)   # 只在两期都有的款里，后续可扩展回流判定

    inserted = skipped = 0
    payloads = []
    for k in new_keys:
        r = cur_map[k]
        pb = int(r["pay_buyers"] or 0)
        # 剔除支付买家数 1-6 的噪音；0 也剔除（没成交不算机会）
        if 1 <= pb <= 6 or pb <= 0:
            skipped += 1
            continue
        payloads.append((
            user.owner_id, k, r["item_title"], r["shop_name"],
            enc_img_url(r.get("img_url")), r.get("item_url"),
            cur_d, prev_d, pb, r.get("pay_buyers_raw"), r.get("rank_no"), "new",
        ))

    if payloads:
        with tx() as c, c.cursor() as cur:
            cur.executemany(
                """INSERT INTO yingd.selection_rank_diff
                   (owner_id, title_key, item_title, shop_name, img_url, item_url,
                    cur_stat_date, prev_stat_date, pay_buyers, pay_buyers_raw, rank_no, diff_kind)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                   ON DUPLICATE KEY UPDATE
                     pay_buyers=VALUES(pay_buyers), pay_buyers_raw=VALUES(pay_buyers_raw),
                     rank_no=VALUES(rank_no), updated_at=NOW()""",
                payloads)
        inserted = len(payloads)

    log_action(user, "snapshot", "rank_diff", str(cur_d),
               detail={"new": len(new_keys), "inserted": inserted, "skipped": skipped})
    return {"ok": True, "cur_date": str(cur_d), "prev_date": str(prev_d),
            "new_found": len(new_keys), "inserted": inserted, "skipped_noise": skipped,
            "note": "剔除支付买家数 1-6 的噪音款；item_id 每期变，用标题归一化识别商品"}


@app.get("/api/rank-diff")
def rank_diff_list(
    user: User = Depends(current_user),
    cur_date: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    status: Optional[str] = None,
    sort: str = "pay_desc",
    page: int = 1,
    page_size: int = 20,
):
    """差异池列表：支持按本期统计日/日期区间/状态筛选。"""
    page, page_size = page_args(page, page_size)
    where, args = ["owner_id=%s"], [user.owner_id]
    if cur_date:
        where.append("cur_stat_date=%s"); args.append(date.fromisoformat(cur_date))
    if date_from:
        where.append("cur_stat_date>=%s"); args.append(date.fromisoformat(date_from))
    if date_to:
        where.append("cur_stat_date<=%s"); args.append(date.fromisoformat(date_to))
    if status:
        where.append("status=%s"); args.append(status)
    w = " AND ".join(where)

    order_map = {
        "pay_desc": "pay_buyers DESC",
        "pay_asc": "pay_buyers ASC",
        "date_desc": "cur_stat_date DESC, pay_buyers DESC",
        "date_asc": "cur_stat_date ASC, pay_buyers DESC",
        "rank_asc": "COALESCE(rank_no,9999) ASC",
    }
    order = order_map.get(sort, order_map["pay_desc"])
    total = scalar(f"SELECT COUNT(*) AS c FROM yingd.selection_rank_diff WHERE {w}", args) or 0
    data = private(
        f"""SELECT * FROM yingd.selection_rank_diff WHERE {w}
            ORDER BY {order} LIMIT %s OFFSET %s""", args + [page_size, (page - 1) * page_size])
    dates = [str(d["d"]) for d in rows(
        """SELECT DISTINCT cur_stat_date AS d FROM yingd.selection_rank_diff
           WHERE owner_id=%s ORDER BY d DESC""", (user.owner_id,))]
    status_counts = {r["status"]: r["c"] for r in rows(
        f"""SELECT status, COUNT(*) AS c FROM yingd.selection_rank_diff
            WHERE {w} GROUP BY status""", args)}
    return {"items": [row_out(r) for r in data], "total": total, "page": page,
            "page_size": page_size, "dates": dates, "status_counts": status_counts}


@app.patch("/api/rank-diff/{did}")
def rank_diff_patch(did: int, body: dict, user: User = Depends(current_user)):
    """标记差异池条目状态（忽略/跟进中/已处理）。"""
    new_status = body.get("status")
    if new_status not in ("new", "ignored", "following", "done"):
        raise api_error(400, "BAD_STATUS", "status 只能是 new/ignored/following/done")
    n = run("""UPDATE yingd.selection_rank_diff SET status=%s WHERE owner_id=%s AND id=%s""",
            (new_status, user.owner_id, did))
    log_action(user, "status", "rank_diff", str(did), to_value=new_status)
    return {"ok": True, "changed": n}


_BF_LOCK = __import__("threading").Lock()   # 防连点重复回填


@app.get("/api/market/est-date-status")
def est_date_status(user: User = Depends(current_user)):
    """看竞店新品表里还差多少条没有上架日（页面按钮旁的提示用）。"""
    try:
        r = one("""SELECT COUNT(*) total,
                          SUM(est_list_date IS NULL) missing,
                          SUM(est_list_date IS NOT NULL) filled
                   FROM yingd.tb_jingdian_xinpin""")
        return {"ok": True, "total": int(r["total"] or 0),
                "missing": int(r["missing"] or 0), "filled": int(r["filled"] or 0)}
    except Exception as e:
        raise api_error(500, "EST_STATUS_FAILED", str(e))


@app.post("/api/market/backfill-est-date")
def backfill_est_date_api(user: User = Depends(current_user)):
    """页面「更新上架日」按钮：给竞店新品回填预估上架日。

    只处理 est_list_date 为空的行，已回填的不动。用商品ID在锚点表上插值估算，
    置信度：高=两侧锚点ID间距≤6亿，中≤15亿，低=外推或间距更大。
    回填后重新扫描，这批款才会进入新品分层筛选。
    """
    if not _BF_LOCK.acquire(blocking=False):
        raise api_error(409, "BACKFILL_RUNNING", "正在回填中，请稍候")
    try:
        import backfill_list_date as bf
        stat = bf.backfill_est_dates(apply=True, only_missing=True)
        log_action(user, "status", "backfill", "tb_jingdian_xinpin",
                   to_value=f"applied={stat['applied']}")
        return {"ok": True, **stat}
    except Exception as e:
        raise api_error(500, "BACKFILL_FAILED", f"回填失败：{e}")
    finally:
        _BF_LOCK.release()


@app.get("/api/market/shop-gap")
def market_shop_gap(
    user: User = Depends(current_user),
    run_id: Optional[str] = None,
    min_gap: int = 1,
    sample: int = Query(6, ge=1, le=20),
):
    """按竞店看缺口：这个店上了哪些款、我店做了没有。

    运营原话：「我还想增加一个市场上做了，但以每个店铺上架的为参考，
    店铺里没有做的给展示出来」。

    数据源是最近一次扫描的结果，所以口径就是爆款池（榜单前 100 ∪ 竞店销量≥1000）。
    没进爆款池的款不在这里 —— 想要某店的完整货盘，那是「市场竞品库」模块的事。
    """
    if not run_id:
        run_id = scalar(
            "SELECT run_id FROM yingd.selection_opportunities WHERE owner_id=%s "
            "ORDER BY id DESC LIMIT 1", (user.owner_id,))
        if not run_id:
            return {"run_id": None, "shops": [], "summary": {"shops": 0, "total": 0,
                                                              "covered": 0, "gap": 0},
                    "note": "还没有扫描过"}

    # 分三层统计，不再把「有相似」混进「缺口」里。
    # 运营 2026-12-08 指出「几乎没相似的不太对」——他看到样本 89%–92% 也被算成缺口，
    # 而这些明显是有相似款的。真实分层：已有同款 15% / 有相似 77% / 完全空白仅 8%。
    # 「缺口」现在只指完全空白（match_level='none'），有相似的单独一列。
    agg = private(
        """SELECT market_shop_name AS shop_name, COUNT(*) AS total,
                  SUM(opportunity_type='already_covered') AS covered,
                  SUM(match_level='similar') AS similar_n,
                  SUM(match_level='none') AS blank_n,
                  MAX(market_sales) AS max_sales, AVG(market_price) AS avg_price
           FROM yingd.selection_opportunities
           WHERE owner_id=%s AND run_id=%s
           GROUP BY market_shop_name
           HAVING blank_n >= %s
           ORDER BY blank_n DESC, similar_n DESC, total DESC""",
        (user.owner_id, run_id, max(0, min_gap)))

    shops = []
    for r in agg:
        shops.append({
            "shop_name": r["shop_name"] or "（未知店铺）",
            "total": int(r["total"] or 0),
            "covered": int(r["covered"] or 0),
            "similar": int(r["similar_n"] or 0),
            "gap": int(r["blank_n"] or 0),          # 缺口 = 完全空白
            "gap_ratio": round(float(r["blank_n"] or 0) / max(1, int(r["total"] or 1)), 4),
            "max_sales": int(r["max_sales"] or 0) if r["max_sales"] is not None else None,
            "avg_price": round(float(r["avg_price"]), 2) if r["avg_price"] is not None else None,
            "samples": [],
        })

    # 每店取几款「我店没做的」做样本，按优先级排。限 4000 行防止一次性拉太多
    need = {s["shop_name"] for s in shops}
    detail = private(
        """SELECT id, market_source_type, market_source_key, market_shop_name, market_title,
                  market_img_url, market_price, market_sales, own_best_score,
                  own_best_img_url, own_best_title, own_best_source_key,
                  jst_best_style_code, jst_best_score, priority_score, opportunity_type
           FROM yingd.selection_opportunities
           WHERE owner_id=%s AND run_id=%s AND match_level='none'
           ORDER BY COALESCE(priority_score,0) DESC LIMIT 4000""", (user.owner_id, run_id))
    by_shop: dict[str, list] = {}
    for r in detail:
        sn = r["market_shop_name"] or "（未知店铺）"
        if sn not in need:
            continue
        lst = by_shop.setdefault(sn, [])
        if len(lst) >= sample:
            continue
        r = row_out(r)
        lst.append({
            "id": r["id"], "source_type": r["market_source_type"],
            "source_key": str(r["market_source_key"]), "title": r["market_title"],
            "img_url": r["market_img_url"], "price": r.get("market_price"),
            "sales": r.get("market_sales"), "score": r.get("own_best_score"),
            "own_img_url": r.get("own_best_img_url"), "own_title": r.get("own_best_title"),
            "own_source_key": r.get("own_best_source_key"),
            "jst_style_code": clean_style_code(r.get("jst_best_style_code")),
            "jst_score": r.get("jst_best_score"),
            "opportunity_type": r["opportunity_type"],
            "priority": r.get("priority_score"),
        })
    for s in shops:
        s["samples"] = by_shop.get(s["shop_name"], [])
        s["gap_ratio"] = round(s["gap"] / max(1, s["total"]), 4)

    total = sum(s["total"] for s in shops)
    covered = sum(s["covered"] for s in shops)
    similar = sum(s["similar"] for s in shops)
    gap = sum(s["gap"] for s in shops)
    return {
        "run_id": run_id,
        "shops": shops,
        "summary": {"shops": len(shops), "total": total, "covered": covered,
                    "similar": similar, "gap": gap, "gap_only_blank": True},
        "note": "缺口只算「完全空白」（我店连相似的都没有）。有相似的单独一列，可以跟但要改。",
    }


@app.get("/api/opportunities")
def list_opportunities(
    user: User = Depends(current_user),
    run_id: Optional[str] = None,
    opportunity_type: Optional[str] = None,
    match_level: Optional[str] = None,
    status: Optional[str] = None,
    min_score: Optional[float] = None,
    max_score: Optional[float] = None,
    title_flag: Optional[str] = None,
    market_shop: Optional[str] = None,
    market_source_type: Optional[str] = None,   # comp/rank/search —— 运营要能区分来源
    sort: str = "own_score_desc",
    page: int = 1,
    page_size: int = 20,
):
    page, page_size = page_args(page, page_size)
    if not run_id:
        run_id = scalar(
            "SELECT run_id FROM yingd.selection_opportunities WHERE owner_id=%s "
            "ORDER BY id DESC LIMIT 1", (user.owner_id,))
        if not run_id:
            return {"items": [], "total": 0, "page": page, "page_size": page_size,
                    "run_id": None, "summary": {"total": 0}, "note": "还没有扫描过"}

    where, args = ["owner_id=%s", "run_id=%s"], [user.owner_id, run_id]
    if market_source_type:
        where.append("market_source_type=%s"); args.append(market_source_type)
    if match_level:
        where.append("match_level=%s"); args.append(match_level)
    if status:
        where.append("status=%s"); args.append(status)
    if min_score is not None:
        where.append("COALESCE(own_best_score,0) >= %s"); args.append(min_score)
    if max_score is not None:
        where.append("COALESCE(own_best_score,0) <= %s"); args.append(max_score)
    if title_flag:
        # suspected = 图分没过线、但标题几乎一致的，最可能是漏判的已覆盖款
        if title_flag == "suspected":
            where.append("own_title_flag IN ('title_same','title_like') "
                         "AND opportunity_type <> 'already_covered'")
        else:
            where.append("own_title_flag=%s"); args.append(title_flag)
    if market_shop:
        # 从「按店铺看缺口」点进来时用
        where.append("market_shop_name=%s"); args.append(market_shop)
    # 档位计数/我的处理计数要跟随筛选（市场来源、店铺、状态…），否则选了竞店新品计数一动不动
    base_w, base_args = " AND ".join(where), list(args)
    if opportunity_type:
        if opportunity_type == "not_covered":
            where.append("opportunity_type <> 'already_covered'")
        else:
            where.append("opportunity_type=%s"); args.append(opportunity_type)

    order_map = {
        "own_score_desc": "COALESCE(own_best_score,0) DESC",
        "own_score_asc": "COALESCE(own_best_score,0) ASC",
        "priority_desc": "COALESCE(priority_score,0) DESC",
        "jst_desc": "COALESCE(jst_best_score,0) DESC",
        "market_sales_desc": "COALESCE(market_sales,0) DESC",
        # 竞店新品：先按上架分层(≤30天在前)，层内按付款人数降序
        "new_tier_pay_desc": "FIELD(market_new_tier,'新品≤15天','新品≤30天','新品31-60天'), "
                             "COALESCE(market_pay_buyers,0) DESC",
        "heat_desc": "COALESCE(market_rank_no,9999) ASC",
        "near_desc": "COALESCE(own_near_n,0) DESC, COALESCE(own_best_score,0) DESC",
    }
    order = order_map.get(sort, order_map["own_score_desc"])
    w = " AND ".join(where)

    total = scalar(f"SELECT COUNT(*) AS c FROM yingd.selection_opportunities WHERE {w}", args) or 0
    data = private(
        f"""SELECT {OPP_COLS} FROM yingd.selection_opportunities
            WHERE {w} ORDER BY {order} LIMIT %s OFFSET %s""",
        args + [page_size, (page - 1) * page_size])
    summary = private(
        f"""SELECT opportunity_type, COUNT(*) AS c FROM yingd.selection_opportunities
            WHERE {base_w} GROUP BY opportunity_type""", base_args)
    # 我的处理状态计数：运营点过「确认机会 / 加入跟进 / 放弃」后，
    # 要能在筛选下拉里直接看到各档多少条，否则点了就找不到（2026-12-09 反馈）。
    status_rows = private(
        f"""SELECT status, COUNT(*) AS c FROM yingd.selection_opportunities
            WHERE {base_w} GROUP BY status""", base_args)
    status_counts = {s["status"] or "new": s["c"] for s in status_rows}
    # 图分判空白、但标题几乎一致的：最可能是"模特图 vs 平铺图"造成的漏判
    t_same = scalar(
        f"""SELECT COUNT(*) AS c FROM yingd.selection_opportunities
            WHERE {base_w} AND opportunity_type <> 'already_covered'
              AND own_title_flag IN ('title_same','title_like')""", base_args) or 0
    out_items = []
    _vmap = load_opp_verdicts(user)
    _cur_ver = (load_index() or {}).get("meta", {}).get("version")
    for r in data:
        r = row_out(r)
        # 聚水潭款号在库里是 SKU 级长串，展示前洗一遍；source_key 留原值不动
        r["jst_best_style_code"] = clean_style_code(r.get("jst_best_style_code"))
        top = r.get("jst_top_json")
        if isinstance(top, str):
            top = jparse_safe(top)
        if isinstance(top, list):
            # 同款在库里是多个 SKU 编码，归一后可能撞名，只留分最高的一条
            seen_codes: dict[str, dict] = {}
            for t in top:
                if not isinstance(t, dict):
                    continue
                t["style_code"] = clean_style_code(t.get("style_code"))
                t["img_url"] = enc_img_url(t.get("img_url"))   # 聚水潭 URL 带中文，统一编码
                if isinstance(t.get("images"), list):
                    t["images"] = [enc_img_url(x) for x in t["images"]]
                prev = seen_codes.get(t["style_code"])
                if prev is None or float(t.get("score") or 0) > float(prev.get("score") or 0):
                    seen_codes[t["style_code"]] = t
                # 2026-12-21：聚水潭候选规则级重排。
            # 竞店款和聚水潭款对不上，主要不是"分数低"，而是图片分数不会读款号。
            # 这里只改展示与复核顺序：款号能互证时优先；颜色差异不扣分；
            # 细肩带/宽肩带等结构冲突和品牌冲突降级。不重建索引、不改训练。
            _mt = str(r.get("market_title") or "")
            _mshop = str(r.get("market_shop_name") or "")
            _mstyle = clean_style_code(r.get("market_source_key") or _mt)
            _mbrands = [b for b in _BRAND_PREFIX if b in (_mt + _mshop)]
            _mstruct = [w for w in ("细肩带", "宽肩带", "无肩带", "抹胸", "吊带", "运动", "哺乳", "前扣") if w in _mt]

            def _jst_rule(t):
                _sc = str(t.get("style_code") or "")
                _name = str(t.get("name") or "")
                _blob = _sc + " " + _name
                _adj = float(t.get("score") or 0)
                tags = []
                if _mstyle and _mstyle.upper() in _sc.upper():
                    _adj += 0.03
                    tags.append("款号互证")
                if _mbrands and any(b in _blob for b in _mbrands):
                    _adj += 0.01
                    tags.append("品牌一致")
                else:
                    _cbrands = [b for b in _BRAND_PREFIX if b in _blob]
                    if _mbrands and _cbrands and not any(b in _cbrands for b in _mbrands):
                        _adj -= 0.04
                        tags.append("品牌待确认")
                _cstruct = [w for w in ("细肩带", "宽肩带", "无肩带", "抹胸", "吊带", "运动", "哺乳", "前扣") if w in _blob]
                if any((a != b and ("肩带" in a or "肩带" in b)) for a in _mstruct for b in _cstruct):
                    _adj -= 0.08
                    tags.append("结构冲突")
                t["rule_score"] = round(_adj, 4)
                t["rule_tags"] = tags
                return _adj

            for _t in seen_codes.values():
                _jst_rule(_t)
            r["jst_top_json"] = sorted(
                seen_codes.values(), key=lambda x: (float(x.get("rule_score") or 0), float(x.get("score") or 0)), reverse=True)
            if r["jst_top_json"]:
                r["jst_best_style_code"] = r["jst_top_json"][0]["style_code"]
                r["jst_best_img_url"] = r["jst_top_json"][0].get("img_url")
                r["jst_best_score"] = r["jst_top_json"][0].get("score")
                r["jst_best_rule_score"] = r["jst_top_json"][0].get("rule_score")
                r["jst_best_rule_tags"] = r["jst_top_json"][0].get("rule_tags")
            # 每个聚水潭款的更新日期（聚水潭侧的 modified）
            try:
                _mod = jst_modified()
                for _t in r["jst_top_json"]:
                    _t["updated"] = _mod.get(str(_t.get("style_code") or ""))
            except Exception:
                pass
        # 我店 Top5：展示「我店还有哪些款像」，不只是 Top1。不清洗，图分同款不涉及款号。
        ot = r.get("own_top_json")
        if isinstance(ot, str):
            ot = jparse_safe(ot)
        if isinstance(ot, list):
            _shopmap = index_shop_map()
            for t in ot:
                if isinstance(t, dict):
                    t["img_url"] = enc_img_url(t.get("img_url"))
                    if not t.get("shop_name"):
                        t["shop_name"] = (_shopmap.get(("ods", str(t.get("source_key"))))
                                          or _shopmap.get(("ods", str(t.get("item_id")))))
        r["own_top_json"] = ot if isinstance(ot, list) else []
        # 款号（我店 ods 的 c_outer_id，存在 keys.json 的 style_code 里）：给卡片在链接ID下面展示
        r["own_best_style_code"] = (r["own_top_json"][0].get("style_code")
                                    if r["own_top_json"] and isinstance(r["own_top_json"][0], dict) else None)
        r["own_best_shop_name"] = index_shop_map().get(("ods", str(r.get("own_best_source_key") or "")))
        # 旧口径标记：人工判定是旧模型版本做的、但仍在覆盖当前分数
        _rec = match_opp_verdict(_vmap, r.get("market_source_type"), r.get("market_source_key"),
                                 r.get("market_shop_name"), r.get("market_title"),
                                 r.get("own_best_source_key"))
        r["human_verdict"] = _rec["verdict"] if _rec else None
        r["human_verdict_version"] = _rec.get("model_version") if _rec else None
        r["human_verdict_stale"] = bool(_rec and _rec.get("model_version") and _cur_ver
                                        and str(_rec.get("model_version")) != str(_cur_ver))
        out_items.append(r)

    # 我店款 → 聚水潭款号：只认精确映射（款号 token 匹配，精度 100%），批量查一次
    own_keys = list({str(r.get("own_best_source_key")) for r in out_items
                     if r.get("own_best_source_key")})
    code_map: dict[str, list] = {}
    if own_keys:
        ph = ",".join(["%s"] * len(own_keys))
        for m in rows(
            f"""SELECT own_source_key, jst_style_code, jst_name, jst_img_url, match_token
                FROM yingd.selection_own_style_map
                WHERE owner_id=%s AND own_source_key IN ({ph})""",
            [user.owner_id] + own_keys):
            code_map.setdefault(str(m["own_source_key"]), []).append({
                "style_code": m["jst_style_code"], "name": m["jst_name"],
                "img_url": m["jst_img_url"], "matched_token": m["match_token"]})
    for r in out_items:
        r["own_jst_codes"] = code_map.get(str(r.get("own_best_source_key") or ""), [])

    # 排名与累计占比：运营 2026-12-07 说「按照占比或者分先后顺序」——
    # 他判的 23 条里前 7 条全对、中间混、后面全错，说明排序本身有效，
    # 那就把「这是第几条、已经看了百分之多少」直接给他，比给一个阈值有用。
    offset = (page - 1) * page_size
    for i, r in enumerate(out_items):
        r["rank_in_list"] = offset + i + 1
        r["seen_ratio"] = round((offset + i) / max(1, total), 4)

    own_shops_cfg = [str(s) for s in (CFG["opportunity"].get("own_shops") or []) if str(s).strip()]
    return {
        "items": out_items, "total": total, "page": page,
        "page_size": page_size, "run_id": run_id,
        "summary": {**{s["opportunity_type"]: s["c"] for s in summary}, "title_suspect": t_same},
        "status_counts": status_counts,
        "type_names": TYPE_NAME,
        # 分数分布：运营不该盯阈值，该知道「看到第几条可以停」。
        # 2026-12-07 按运营 23 条判定看，排序本身是有效的（前 7 条全对、后面全错），
        # 所以除了分档，把每一段的条数/占比也给他。
        "score_bands": _score_bands(user.owner_id, run_id, total),
        "pools": index_pools(own_shops_cfg),
        "thresholds": dict(CFG["opportunity"], **effective_thresholds()),
        "index_version": _cur_ver,
        "own_shops": own_shops_cfg,
        "own_shop_options": own_shop_list(),
    }


class OppPatch(Strict):
    status: Optional[str] = None
    note: Optional[str] = None
    # 人工判定：same=确认已有同款；diff=其实是不同款（应算机会点）；空=清除判定
    human_verdict: Optional[str] = None


@app.patch("/api/opportunities/{oid}")
def patch_opportunity(oid: int, body: OppPatch, user: User = Depends(current_user)):
    payload = body.model_dump(exclude_none=True)
    if not payload:
        return {"ok": True, "changed": 0}
    if "status" in payload and payload["status"] not in ("new", "confirmed", "following", "dropped"):
        raise api_error(400, "BAD_STATUS", "status 只能是 new/confirmed/following/dropped")

    hv = payload.get("human_verdict")
    if hv is not None:
        if hv not in ("same", "diff", "similar", ""):
            raise api_error(400, "BAD_VERDICT", "human_verdict 只能是 same / diff / similar / 空")
        opp = one("""SELECT market_source_type, market_source_key, market_shop_name, market_title,
                            own_best_source_key, own_best_score
                     FROM yingd.selection_opportunities
                     WHERE owner_id=%s AND id=%s""", (user.owner_id, oid))
        if not opp:
            raise api_error(404, "OPP_NOT_FOUND", "机会点不存在")
        st, sk = opp["market_source_type"], str(opp["market_source_key"])
        _ik = market_identity_key(st, opp.get("market_shop_name"), opp.get("market_title"))
        _ver = (load_index() or {}).get("meta", {}).get("version")
        if hv == "":
            run("""DELETE FROM yingd.selection_opportunity_verdicts
                   WHERE owner_id=%s AND ((source_type=%s AND source_key=%s) OR identity_key=%s)""",
                (user.owner_id, st, sk, _ik))
        else:
            run("""INSERT INTO yingd.selection_opportunity_verdicts
                     (owner_id, source_type, source_key, verdict, note,
                      identity_key, model_version, own_source_key, judged_score)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
                   ON DUPLICATE KEY UPDATE verdict=VALUES(verdict), note=VALUES(note),
                     identity_key=VALUES(identity_key), model_version=VALUES(model_version),
                     own_source_key=VALUES(own_source_key), judged_score=VALUES(judged_score)""",
                (user.owner_id, st, sk, hv, payload.get("note"), _ik, _ver,
                 opp.get("own_best_source_key"), opp.get("own_best_score")))
        log_action(user, "verdict", "opportunity", str(oid), to_value=hv)
        if not [k for k in payload if k not in ("human_verdict", "note")]:
            return {"ok": True, "changed": 1, "need_rescan": True}

    sets, args = [], []
    if "status" in payload:
        sets.append("status=%s"); args.append(payload["status"])
    if "note" in payload:
        sets.append("note=%s"); args.append(payload["note"])
    if not sets:
        return {"ok": True, "changed": 1, "need_rescan": True}
    args += [user.owner_id, oid]
    n = run(f"UPDATE yingd.selection_opportunities SET {', '.join(sets)} WHERE owner_id=%s AND id=%s", args)
    log_action(user, "status", "opportunity", str(oid), to_value=payload.get("status"))
    return {"ok": True, "changed": n, "need_rescan": bool(hv)}


@app.get("/api/opportunities/export")
def export_opportunities(
    user: User = Depends(current_user),
    run_id: Optional[str] = None,
    opportunity_type: Optional[str] = None,
    title_flag: Optional[str] = None,
):
    if not run_id:
        run_id = scalar("SELECT run_id FROM yingd.selection_opportunities WHERE owner_id=%s "
                        "ORDER BY id DESC LIMIT 1", (user.owner_id,))
        if not run_id:
            raise api_error(404, "NO_RUN", "还没有扫描记录")
    where, args = ["owner_id=%s", "run_id=%s"], [user.owner_id, run_id]
    if opportunity_type:
        # not_covered 是「按店铺看缺口」专用的虚拟档：只要我店没同款的
        if opportunity_type == "not_covered":
            where.append("opportunity_type <> 'already_covered'")
        else:
            where.append("opportunity_type=%s"); args.append(opportunity_type)
    if title_flag:
        if title_flag == "suspected":
            where.append("own_title_flag IN ('title_same','title_like') "
                         "AND opportunity_type <> 'already_covered'")
        else:
            where.append("own_title_flag=%s"); args.append(title_flag)
    data = private(
        f"""SELECT {OPP_COLS} FROM yingd.selection_opportunities
            WHERE {' AND '.join(where)}
            ORDER BY COALESCE(own_best_score,0) DESC LIMIT 5000""", args)

    # 我店款对应的聚水潭款号：运营拿到 CSV 是要照着款号下单的，这一列必须有
    own_keys = list({str(r.get("own_best_source_key")) for r in data if r.get("own_best_source_key")})
    code_map: dict[str, list] = {}
    if own_keys:
        ph = ",".join(["%s"] * len(own_keys))
        for m in rows(
            f"""SELECT own_source_key, jst_style_code FROM yingd.selection_own_style_map
                WHERE owner_id=%s AND own_source_key IN ({ph})""",
            [user.owner_id] + own_keys):
            code_map.setdefault(str(m["own_source_key"]), []).append(m["jst_style_code"])

    return csv_response(
        f"opportunities_{run_id}.csv",
        ["市场来源", "市场商品ID", "商品链接", "店铺", "标题", "价格", "销量", "排名", "爆款原因",
         "预估上架日期",
         "我店最像商品", "我店相似分", "匹配档", "我店款对应聚水潭款号",
         "我店标题最像商品", "标题相似分", "标题标记",
         "聚水潭款号", "聚水潭相似分",
         "机会类型", "优先级", "状态", "备注"],
        [[r["market_source_type"], r["market_item_id"], r.get("market_item_url"), r["market_shop_name"], r["market_title"],
          r["market_price"], r["market_sales"], r["market_rank_no"], r["hot_reason"],
          r.get("market_est_list_date"),
          r["own_best_item_id"] or r["own_best_source_key"], r["own_best_score"], r["match_level"],
          " / ".join(code_map.get(str(r.get("own_best_source_key") or ""), [])),
          (jparse_safe(r.get("own_title_json")) or {}).get("source_key"),
          r.get("own_title_score"), r.get("own_title_flag"),
          r["jst_best_style_code"], r["jst_best_score"],
          TYPE_NAME.get(r["opportunity_type"], r["opportunity_type"]),
          r["priority_score"], r["status"], r["note"]] for r in data])


@app.get("/api/opportunities/runs")
def opportunity_runs(user: User = Depends(current_user)):
    data = private(
        """SELECT run_id, COUNT(*) AS total,
                  SUM(opportunity_type='already_covered') AS covered,
                  SUM(opportunity_type='high_similar') AS high_similar,
                  SUM(opportunity_type='weak_similar') AS weak_similar,
                  SUM(opportunity_type='blank') AS blank,
                  MIN(created_at) AS created_at
           FROM yingd.selection_opportunities WHERE owner_id=%s
           GROUP BY run_id ORDER BY MIN(id) DESC LIMIT 20""", (user.owner_id,))
    out = []
    for r in data:
        r = row_out(r)
        for k in ("total", "covered", "high_similar", "weak_similar", "blank"):
            r[k] = int(r.get(k) or 0)   # SUM 在 MySQL 里是 Decimal，别把 478.0 甩给前端
        out.append(r)
    return {"runs": out}


# --------------------------- 对标看板 ---------------------------

@app.get("/api/dashboard/summary")
def dashboard_summary(user: User = Depends(current_user)):
    bra = bra_like()
    oid = user.owner_id
    # i_id 是 SKU 级编码，同款因包装规格会拆多条，所以先洗再数，不然会虚高
    own_ids = rows("""SELECT DISTINCT i_id FROM wanpan.jst_dwd_mall_item
                      WHERE remark LIKE %s AND i_id NOT LIKE %s""", (bra, "下架%"))
    own_styles = len({clean_style_code(r["i_id"]) for r in own_ids})
    return {
        "own_styles": own_styles,
        "own_skus": len(own_ids),
        "competitor_items": scalar("""SELECT COUNT(DISTINCT item_id) AS c FROM yingd.tb_comp_shop_goods
                                      WHERE keyword LIKE %s""", (bra,)) or 0,
        "watchlist": scalar("""SELECT COUNT(*) AS c FROM yingd.selection_watchlist
                               WHERE owner_id=%s AND status='active'""", (oid,)) or 0,
        "candidates": scalar("""SELECT COUNT(*) AS c FROM yingd.selection_candidates
                                WHERE owner_id=%s""", (oid,)) or 0,
        "following": scalar("""SELECT COUNT(*) AS c FROM yingd.selection_candidates
                               WHERE owner_id=%s AND status='follow'""", (oid,)) or 0,
        "judgements": scalar("""SELECT COUNT(*) AS c FROM yingd.selection_similarity_judgements
                                WHERE owner_id=%s""", (oid,)) or 0,
        "confirmed_same_item": scalar(
            """SELECT COUNT(*) AS c FROM yingd.selection_similarity_judgements
               WHERE owner_id=%s AND conclusion IN ('同款','同款（同商品不同主图）')""", (oid,)) or 0,
    }


@app.get("/api/dashboard/own-similar")
def dashboard_own_similar(
    user: User = Depends(current_user),
    page: int = 1,
    page_size: int = 20,
    min_score: float = 0.0,
):
    """自己店铺的款，按与市场的最相似分排序（来自已保存的判定/检索记录）。"""
    page, page_size = page_args(page, page_size)
    total = scalar(
        """SELECT COUNT(*) AS c FROM yingd.selection_similarity_judgements
           WHERE owner_id=%s AND base_source_type='jst' AND COALESCE(score_fused,0) >= %s""",
        (user.owner_id, min_score)) or 0
    data = private(
        """SELECT base_source_key AS style_code, base_img_url AS image_url,
                  target_source_type, target_source_key, target_img_url,
                  score_fused, conclusion, confidence
           FROM yingd.selection_similarity_judgements
           WHERE owner_id=%s AND base_source_type='jst' AND COALESCE(score_fused,0) >= %s
           ORDER BY COALESCE(score_fused,0) DESC LIMIT %s OFFSET %s""",
        (user.owner_id, min_score, page_size, (page - 1) * page_size))
    return {"items": [row_out(r) for r in data], "total": total, "page": page, "page_size": page_size}


@app.get("/api/dashboard/market-similar")
def dashboard_market_similar(
    user: User = Depends(current_user),
    page: int = 1,
    page_size: int = 20,
    min_score: float = 0.0,
):
    page, page_size = page_args(page, page_size)
    total = scalar(
        """SELECT COUNT(*) AS c FROM yingd.selection_similarity_judgements
           WHERE owner_id=%s AND base_source_type<>'jst' AND COALESCE(score_fused,0) >= %s""",
        (user.owner_id, min_score)) or 0
    data = private(
        """SELECT base_source_type, base_source_key, base_img_url, target_source_type,
                  target_source_key, target_img_url, score_fused, conclusion, confidence
           FROM yingd.selection_similarity_judgements
           WHERE owner_id=%s AND base_source_type<>'jst' AND COALESCE(score_fused,0) >= %s
           ORDER BY COALESCE(score_fused,0) DESC LIMIT %s OFFSET %s""",
        (user.owner_id, min_score, page_size, (page - 1) * page_size))
    return {"items": [row_out(r) for r in data], "total": total, "page": page, "page_size": page_size}


@app.get("/api/dashboard/competitor-sales")
def dashboard_competitor_sales(user: User = Depends(current_user), limit: int = 20):
    bra = bra_like()
    limit = min(int(limit or 20), 100)
    data = rows(
        """SELECT item_id, shop_name, item_title, img_url, price, sales_num, stat_date
           FROM (
             SELECT *, ROW_NUMBER() OVER (PARTITION BY item_id ORDER BY stat_date DESC) rn
             FROM yingd.tb_comp_shop_goods WHERE keyword LIKE %s
           ) x WHERE rn = 1
           ORDER BY COALESCE(sales_num,0) DESC LIMIT %s""",
        (bra, limit))
    return {"items": [row_out(r) for r in data]}


@app.get("/api/dashboard/bra-clusters")
def dashboard_bra_clusters(user: User = Depends(current_user)):
    """同款簇只算已确认同款，不把“高度相似”并进来，避免撞款风险虚高。"""
    data = private(
        """SELECT base_source_type, base_source_key, COUNT(*) AS same_item_count,
                  MAX(score_fused) AS best_score
           FROM yingd.selection_similarity_judgements
           WHERE owner_id=%s AND conclusion IN ('同款','同款（同商品不同主图）')
           GROUP BY base_source_type, base_source_key
           HAVING COUNT(*) >= 1
           ORDER BY same_item_count DESC LIMIT 100""",
        (user.owner_id,))
    crowded = [r for r in data if (r["same_item_count"] or 0) >= 3]
    return {
        "clusters": [row_out(r) for r in data],
        "cluster_count": len(data),
        "crowded_count": len(crowded),
        "crowded": [row_out(r) for r in crowded],
        "rule": "仅统计已确认同款/同款（同商品不同主图），高度相似不并入",
    }


@app.get("/api/dashboard/price-bands")
def dashboard_price_bands(user: User = Depends(current_user)):
    bra = bra_like()
    bands = [(0, 30), (30, 50), (50, 80), (80, 120), (120, 200), (200, 99999)]
    out = []
    for lo, hi in bands:
        c = scalar(
            """SELECT COUNT(DISTINCT item_id) AS c FROM (
                 SELECT item_id, price, ROW_NUMBER() OVER (PARTITION BY item_id ORDER BY stat_date DESC) rn
                 FROM yingd.tb_comp_shop_goods WHERE keyword LIKE %s
               ) x WHERE rn=1 AND price >= %s AND price < %s""",
            (bra, lo, hi)) or 0
        out.append({"band": f"{lo}-{hi if hi < 99999 else '+'}", "count": c})
    return {"bands": out, "source": "竞店主图库最新一日价格"}


# --------------------------- 备份与恢复 ---------------------------

BACKUP_TABLES = [
    ("selection_new_product_states", "id"),
    ("selection_watchlist", "id"),
    ("selection_competitor_snapshots", "id"),
    ("selection_similarity_judgements", "id"),
    ("selection_candidates", "id"),
]


@app.get("/api/backup/export")
def backup_export(user: User = Depends(current_user)):
    from decimal import Decimal

    def clean(v):
        if isinstance(v, Decimal):
            return float(v)
        if isinstance(v, (date, datetime)):
            return fmt_dt(v)
        return v

    data = {"version": 1, "exported_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "tables": {}}
    for table, _ in BACKUP_TABLES:
        rs = private(f"SELECT * FROM yingd.{table} WHERE owner_id=%s", (user.owner_id,))
        data["tables"][table] = [{k: clean(v) for k, v in r.items() if k != "owner_id"} for r in rs]
    payload = json.dumps(data, ensure_ascii=False, indent=2)
    return StreamingResponse(
        iter([payload.encode("utf-8")]),
        media_type="application/json; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="selection_backup_{date.today():%Y%m%d}.json"'},
    )


@app.post("/api/backup/import")
async def backup_import(request: Request, confirm: bool = False, user: User = Depends(current_user)):
    if not confirm:
        raise api_error(400, "CONFIRM_REQUIRED", "导入恢复必须带 confirm=true")
    body = await request.json()
    guard_no_owner_in_body(body)
    if int(body.get("version") or 0) != 1:
        raise api_error(422, "BAD_VERSION", "备份文件版本不受支持")
    tables = body.get("tables") or {}
    stats = {}
    for table, _ in BACKUP_TABLES:
        rs = tables.get(table) or []
        if not rs:
            stats[table] = 0
            continue
        cols = [c for c in rs[0].keys() if c != "owner_id"]
        if not cols:
            stats[table] = 0
            continue
        ph = ",".join(["%s"] * (len(cols) + 1))
        sql = f"REPLACE INTO yingd.{table} (owner_id, {','.join(cols)}) VALUES ({ph})"
        with tx() as c, c.cursor() as cur:
            for r in rs:
                cur.execute(sql, [user.owner_id] + [r.get(k) for k in cols])
        stats[table] = len(rs)
    log_action(user, "restore", "batch", None, detail=stats)
    return {"ok": True, "restored": stats, "note": "只写入当前 Token 对应的 owner，不覆盖其他运营数据"}


# --------------------------- 索引维护 ---------------------------

@app.get("/api/admin/image-index/status")
def admin_index_status(user: User = Depends(current_user)):
    st = index_status()
    return {
        **st,
        "index_dir": INDEX_DIR,
        "expected_count": None,
        "note": "索引由 build_index.py 在本机离线构建，服务进程不承担编码任务",
    }


@app.post("/api/admin/image-index/build")
def admin_index_build(user: User = Depends(current_user)):
    raise api_error(503, "BUILD_OFFLINE_ONLY",
                    "建库请在服务器上运行 python build_index.py --source all，HTTP 请求内不做几十万张编码")


@app.post("/api/admin/image-index/validate")
def admin_index_validate(user: User = Depends(current_user)):
    st = index_status()
    if not st.get("ready"):
        raise api_error(503, "INDEX_NOT_READY", "索引未构建")
    return {"ok": True, "version": st.get("version"), "count": st.get("count"),
            "note": "库图自查（Top1 应命中自身）请在 build_index.py --validate 中执行"}


@app.post("/api/admin/image-index/activate")
def admin_index_activate(version: str, user: User = Depends(current_user)):
    raise api_error(503, "ACTIVATE_OFFLINE_ONLY", "索引切换请在服务器上用 build_index.py --activate 完成")


# --------------------------- 前端静态页 ---------------------------

@app.get("/")
def index_page():
    path = os.path.join(BASE_DIR, "index.html")
    if not os.path.exists(path):
        raise api_error(404, "NO_FRONTEND", "index.html 不存在")
    # 禁用缓存，避免浏览器拿旧 index.html（2026-12-17 用户反馈改了页面没变化）
    return FileResponse(path, media_type="text/html; charset=utf-8",
                        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                                 "Pragma": "no-cache", "Expires": "0"})


def print_banner():
    host = CFG["app"].get("host", "127.0.0.1")
    port = int(CFG["app"].get("port", 8848))
    print("=" * 62)
    print("  天猫文胸选品工作台 · 服务已启动")
    print(f"  页面地址： http://{host}:{port}/")
    print(f"  接口文档： http://{host}:{port}/api/docs")
    print(f"  只读模式： {'开' if CFG['app'].get('read_only') else '关'}")
    if TOKENS:
        print(f"  已配置 {len(TOKENS)} 个访问令牌")
    elif LOCAL_OWNER:
        print(f"  [提醒] 未配置 auth.tokens，仅本机访问时使用 owner_id={LOCAL_OWNER}")
    else:
        print("  [致命] 既没有 auth.tokens 也没有 local_owner_id，所有业务接口都会返回 401")
    print("=" * 62)



@app.get("/api/system/params")
def system_params(user: User = Depends(current_user)):
    """页面「使用说明」引用的阈值/索引版本等，改配置自动跟着变，不再写死在文案里。"""
    oc = CFG.get("opportunity") or {}
    idx = load_index() or {}
    meta = idx.get("meta") or {}
    return {
        "index_name": _INDEX_NAME,
        "index_version": meta.get("version"),
        "index_count": meta.get("count"),
        "thresholds": effective_thresholds(),
        "thresholds_raw": {
            "same_threshold": oc.get("same_threshold"),
            "dinov3_same_threshold": oc.get("dinov3_same_threshold"),
            "high_similar_threshold": oc.get("high_similar_threshold"),
            "similar_threshold": oc.get("similar_threshold"),
            "jst_min": oc.get("jst_min"),
        },
        "rank_top": int(oc.get("rank_top", 300)),
        "jst_blend": {"clip": 0.9, "color": 0.1, "tex": 0.0},
    }


# ============ 每日自动任务（2026-12-16）：上架日回填 + 聚水潭新图索引 ============
_import_threading = __import__("threading")
_SCHED_RUNNING = {"estdate": False, "daily_update": False}
_SCHED_STARTED = {"flag": False}
_SCHED_STATE_PATH = os.path.join(BASE_DIR, "scheduler_state.json")


def _sched_times():
    sc = CFG.get("schedule") or {}
    return {"estdate": str(sc.get("estdate_time") or "07:45"),
            "daily_update": str(sc.get("daily_update_time") or "08:30")}


def _sched_state():
    try:
        return json.loads(open(_SCHED_STATE_PATH, encoding="utf-8").read())
    except Exception:
        return {}


def _sched_save(st):
    try:
        with open(_SCHED_STATE_PATH, "w", encoding="utf-8") as f:
            json.dump(st, f, ensure_ascii=False, indent=1)
    except Exception:
        pass


def _task_estdate():
    if not _BF_LOCK.acquire(blocking=False):
        return "已有回填正在进行，跳过"
    try:
        import backfill_list_date as bf
        stat = bf.backfill_est_dates(apply=True, only_missing=True)
        return f"已回填 {stat.get('applied', 0)} 条"
    finally:
        _BF_LOCK.release()


def _task_daily_update():
    import subprocess
    p = subprocess.run([sys.executable, "-u", os.path.join(BASE_DIR, "daily_update.py")],
                       cwd=BASE_DIR, capture_output=True, text=True, timeout=7200)
    lines = [l.strip() for l in ((p.stdout or "") + "\n" + (p.stderr or "")).splitlines() if l.strip()]
    tail = " | ".join(lines[-3:]) if lines else ("ok" if p.returncode == 0 else f"rc={p.returncode}")
    return tail[:400]


_SCHED_TASKS = {
    "estdate": {"label": "更新竞店新品的上架日", "fn": _task_estdate},
    "daily_update": {"label": "聚水潭新图索引 + 重扫（每日增量）", "fn": _task_daily_update},
}


def _sched_run(task, source="定时"):
    if _SCHED_RUNNING.get(task):
        return False
    _SCHED_RUNNING[task] = True

    def _do():
        t0 = time.time()
        ok = True
        try:
            msg = str(_SCHED_TASKS[task]["fn"]())
        except Exception as e:
            ok = False
            msg = f"{type(e).__name__}: {e}"
        st = _sched_state()
        st[task] = {"last_run": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "ok": ok,
                    "msg": msg[:400], "source": source, "elapsed": round(time.time() - t0, 1)}
        _sched_save(st)
        _SCHED_RUNNING[task] = False

    _import_threading.Thread(target=_do, daemon=True).start()
    return True


def _sched_loop():
    while True:
        try:
            now = datetime.now()
            hm = now.strftime("%H:%M")
            today = now.strftime("%Y-%m-%d")
            for task, t in _sched_times().items():
                if hm != t or task not in _SCHED_TASKS:
                    continue
                if str((_sched_state().get(task) or {}).get("last_run", "")).startswith(today):
                    continue
                _sched_run(task, "定时")
        except Exception as e:
            print("[sched]", e, flush=True)
        time.sleep(20)


def ensure_scheduler_started():
    if _SCHED_STARTED["flag"]:
        return
    _SCHED_STARTED["flag"] = True
    _import_threading.Thread(target=_sched_loop, daemon=True).start()


@app.get("/api/scheduler/status")
def scheduler_status(user: User = Depends(current_user)):
    st = _sched_state()
    times = _sched_times()
    now = datetime.now()
    out = []
    for k, meta in _SCHED_TASKS.items():
        try:
            hh, mm = [int(x) for x in (times[k] or "00:00").split(":")]
        except Exception:
            hh, mm = 0, 0
        nxt = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if nxt <= now:
            nxt += timedelta(days=1)
        rec = st.get(k) or {}
        out.append({"task": k, "label": meta["label"], "time": times[k],
                    "next_run": nxt.strftime("%Y-%m-%d %H:%M"),
                    "running": bool(_SCHED_RUNNING.get(k)),
                    "last_run": rec.get("last_run"), "ok": rec.get("ok"), "msg": rec.get("msg"),
                    "source": rec.get("source"), "elapsed": rec.get("elapsed")})
    return {"tasks": out, "now": now.strftime("%Y-%m-%d %H:%M:%S")}


@app.post("/api/scheduler/run")
def scheduler_run(payload: dict = Body(...), user: User = Depends(current_user)):
    task = str((payload or {}).get("task") or "")
    if task not in _SCHED_TASKS:
        raise api_error(422, "BAD_TASK", "未知任务")
    started = _sched_run(task, "手动")
    return {"ok": True, "started": started, "note": "已开始" if started else "任务正在运行中"}


if __name__ == "__main__":
    import uvicorn

    print_banner()
    ensure_scheduler_started()
    uvicorn.run(app, host=CFG["app"].get("host", "127.0.0.1"),
                port=int(os.environ.get("WB_PORT", CFG["app"].get("port", 8848))), log_level="info")
