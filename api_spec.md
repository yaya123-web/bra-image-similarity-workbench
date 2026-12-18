# 天猫文胸选品工作台 · API 接口清单

> 状态：待用户确认后实现。  
> 六张工作台表已建立于 MySQL `yingd` 库。  
> 基础路径：`/api`。  
> 前端只调用 API，不直连 MySQL。  
> 所有业务接口都必须携带 `Authorization: Bearer <token>`。

## 1. 通用约定

### 1.1 鉴权与隔离

- 服务端根据 Token 映射出 `owner_id`。
- 请求体、查询参数中禁止出现 `owner_id`；出现也忽略并拒绝。
- 所有私有表查询强制注入 `WHERE owner_id = 当前用户`。
- 市场公共表只读，按配置中的文胸类目路径筛选。

### 1.2 分页

请求：

```text
page=1&page_size=20
```

响应：

```json
{
  "items": [],
  "total": 0,
  "page": 1,
  "page_size": 20
}
```

`page_size` 最大 100。百条以上数据必须分页，禁止一次返回全表。

### 1.3 错误格式

```json
{
  "error": {
    "code": "DIFFERENTIATION_REQUIRED",
    "message": "转为跟款前必须填写差异化点",
    "details": null
  }
}
```

常用状态码：

- `400` 参数错误
- `401` Token 无效或缺失
- `403` 无权访问该数据
- `404` 资源不存在
- `409` 重复导入或状态冲突
- `422` 业务规则校验失败
- `500` 服务端错误

## 2. 鉴权与系统

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/me` | 返回当前运营名称、owner_id 脱敏标识、可用模块 |
| GET | `/api/system/status` | 数据库、图库索引、模型是否可用 |
| GET | `/api/system/config` | 返回前端可用的类目配置、评分权重、阈值，不返回任何凭证 |
| GET | `/api/health` | 本地健康检查，不需要业务数据 |

`/api/me` 示例：

```json
{
  "display_name": "运营A",
  "owner_key": "u_7f3a",
  "modules": ["new_products", "competitors", "candidates", "benchmark"]
}
```

## 3. 首屏“今天要处理”

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/today` | 汇总待处理项与数量 |

查询参数：

- `date`：默认服务器当天，格式 `YYYY-MM-DD`。

返回四组：

```json
{
  "date": "2026-12-04",
  "new_products": {"count": 0, "items": []},
  "due_checks": {"count": 0, "items": []},
  "fast_growth": {"count": 0, "items": []},
  "pending_candidates": {"count": 0, "items": []}
}
```

逾期项带 `is_overdue: true`，由后端按服务器日期判断。

## 4. 上新监控

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/new-products` | 聚水潭上新款列表 |
| PATCH | `/api/new-products/{style_code}/state` | 爆款标记、已处理、备注 |
| POST | `/api/new-products/{style_code}/candidate` | 加入候选池 |
| GET | `/api/new-products/export` | 导出当前筛选结果 CSV |

### 4.1 列表参数

- `page`、`page_size`
- `date_from`、`date_to`：按 `dt`
- `updated_before_days=2`：前天更新的款
- `is_hit=true|false`
- `is_processed=true|false`
- `keyword`：款号、供应商、品牌
- `sort=dt_desc|dt_asc`

返回字段：

```text
style_code, dt, supplier_name, brand, category, image_url,
is_hit, is_processed, note, source_key
```

### 4.2 状态更新

请求：

```json
{
  "is_hit": true,
  "is_processed": false,
  "note": "已安排打样"
}
```

只允许修改当前运营自己的状态记录。

### 4.3 加入候选池

请求：

```json
{
  "highlight": "",
  "similarity_type": "局部相似",
  "is_no_return": false
}
```

初始状态固定为 `pending`，差异化点可为空，但后续转 `follow` 时强制校验。

## 5. 市场竞品库

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/competitors` | 统一竞品列表，图片卡片数据源 |
| POST | `/api/competitors/import` | 批量导入 CSV/JSON |
| POST | `/api/competitors/batch` | 批量开始排查、存快照、入候选池、改状态 |
| POST | `/api/competitors/{source_type}/{source_key}/watch` | 加入当前运营关注夹 |
| DELETE | `/api/competitors/{source_type}/{source_key}/watch` | 移出关注夹 |
| GET | `/api/competitors/{source_type}/{source_key}/history` | 价格/销量/主图变更历史 |

### 5.1 列表参数

- `page`、`page_size`
- `source_type=comp|rank|search|ods`
- `keyword`：对应类目
- `shop_name`
- `price_min`、`price_max`
- `sales_min`
- `date_from`、`date_to`
- `sort=sales_desc|price_asc|price_desc|date_desc`
- `watch_status=all|watched|unwatched`

返回字段：

```text
source_type, source_key, item_id, style_code, shop_name, item_name,
item_url, image_url, category, price, sales_num, pay_buyers,
collected_at, is_watched, next_check_date
```

### 5.2 批量导入

支持：

- `multipart/form-data` 上传 CSV；
- JSON 数组，单次最多 1000 条。

统一字段：

```text
source_type, shop_name, keyword, item_id, item_name, item_url,
image_url, price, sales_num, pay_buyers, collected_at
```

校验：

- 主图只保存 URL，不下载图片入库；
- 重复键按 `source_type + source_key` 更新，不重复新增；
- 每行返回成功/失败原因；
- 失败行不影响其他行；
- 导入结果写入操作日志。

响应：

```json
{
  "batch_id": "imp_20261204_001",
  "total": 120,
  "inserted": 100,
  "updated": 15,
  "failed": 5,
  "errors": [{"row": 8, "reason": "图片URL为空"}]
}
```

### 5.3 批量操作

请求：

```json
{
  "items": [
    {"source_type": "comp", "source_key": "item_123"},
    {"source_type": "search", "source_key": "hash_456"}
  ],
  "action": "watch",
  "payload": {}
}
```

允许动作：

- `watch`：加入关注夹，默认 `next_check_date = 今天 + 15 天`
- `unwatch`
- `snapshot`：抓取当前价格、销量、主图并追加快照
- `candidate`：加入候选池
- `check_done`：标记本次排查完成，并更新下次排查日

单次最多 500 条；逐条返回结果。

## 6. 候选池

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/candidates` | 候选池列表 |
| POST | `/api/candidates` | 新建候选 |
| PATCH | `/api/candidates/{candidate_code}` | 修改亮点、差异化、状态、评分 |
| GET | `/api/candidates/{candidate_code}` | 候选详情与判定记录 |
| POST | `/api/candidates/{candidate_code}/score` | 按 config 权重计算潜力分 |
| GET | `/api/candidates/export` | 导出当前运营候选池 CSV |

### 6.1 状态流转

```text
pending → follow → launched
pending → drop
follow → drop
drop → pending（允许重新评估）
```

`follow` 校验：

```text
differentiation 去空格后不能为空
highlight 去空格后不能为空
至少存在一条同款或高度相似判定记录
```

不满足返回 `422`：

```json
{
  "error": {
    "code": "DIFFERENTIATION_REQUIRED",
    "message": "转为跟款前必须填写我的亮点和差异化点",
    "details": {"missing": ["highlight", "differentiation"]}
  }
}
```

### 6.2 评分

请求可包含五项 1–5 分：

```json
{
  "score_growth": 4,
  "score_sales": 3,
  "score_price": 5,
  "score_similarity": 4,
  "score_competition": 2
}
```

服务端按 `config.yaml` 权重计算：

- `potential_score`
- `recommendation = follow|watch|avoid`

返回计算明细，前端必须标注“辅助判断，不替代人工决策”。

## 7. 以图搜同款

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/similarity/search` | 以商品图检索 Top-N，同步返回 |
| POST | `/api/similarity/judge` | 对两个 SPU 执行结构化同款判定 |
| POST | `/api/similarity/judge/manual` | 保存人工逐维判定 |
| GET | `/api/similarity/judgements` | 当前运营的判定记录 |
| GET | `/api/similarity/judgements/{id}` | 判定详情 |

### 7.1 检索请求

二选一：

```json
{
  "query": {"source_type": "jst", "source_key": "style_123"},
  "top_k": 50,
  "min_score": 0.5,
  "filters": {
    "source_types": ["comp", "rank", "search", "ods"],
    "category": "文胸"
  }
}
```

或使用临时上传图：

```text
multipart/form-data: file=<jpg/png/webp>, top_k=50
```

临时图片只用于本次检索，不落业务库。

响应：

```json
{
  "query_source": {"source_type": "jst", "source_key": "style_123"},
  "took_ms": 8300,
  "index_version": "clip-b16-p1",
  "items": [
    {
      "rank": 1,
      "source_type": "comp",
      "source_key": "item_123",
      "style_code": "OB5DYT0563",
      "shop_name": "竞店A",
      "image_url": "https://...",
      "score_whole": 0.9621,
      "score_body": null,
      "score_cup": null,
      "score_fused": 0.9621,
      "view_hits": 1,
      "is_exact": false
    }
  ]
}
```

约束：

- 第一阶段只有整图视角时，本体和罩杯分返回 `null`，不伪造 0；
- 检索分不直接写为“同款”结论；
- 超过服务端超时返回 `504`，不无限挂起。

### 7.2 结构化判定请求

```json
{
  "base": {"source_type": "jst", "source_key": "style_123"},
  "target": {"source_type": "comp", "source_key": "item_123"},
  "judge_mode": "manual"
}
```

`judge_mode`：

- `manual`：返回待判定表单，不自动下结论；
- `ai`：配置了视觉模型时调用，未配置返回 `503 MODEL_NOT_CONFIGURED`，不降级伪造。

AI 判定结果必须通过 JSON Schema 校验，并按 `prompts/bra_similarity_prompt.txt` 的五个维度输出；字段不合法时返回无法判断，不猜测。

### 7.3 人工判定提交

```json
{
  "base": {"source_type": "jst", "source_key": "style_123"},
  "target": {"source_type": "comp", "source_key": "item_123"},
  "dimensions": [
    {"dimension": "杯型", "result": "一致", "evidence": "均为3/4杯"},
    {"dimension": "钢圈", "result": "一致", "evidence": "均无钢圈"},
    {"dimension": "背型", "result": "一致", "evidence": "常规背扣"},
    {"dimension": "肩带走向", "result": "看不清", "evidence": "被头发遮挡"},
    {"dimension": "花纹工艺", "result": "一致", "evidence": "光面无痕"}
  ],
  "conclusion": "高度相似",
  "confidence": 72,
  "key_difference": "肩带不可见",
  "reason": "商品层可见维度一致，但肩带信息不足"
}
```

服务端校验：

- 五个维度必须齐全；
- 任一商品层决定性维度不一致，不能提交“同款”；
- 信息不足只能提交“无法判断”或“高度相似”，不能猜；
- 保存原始图片 URL、判定方式、模型/提示词版本和操作人。

## 8. 对标看板

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/dashboard/summary` | 首屏统计卡 |
| GET | `/api/dashboard/own-similar` | 自己店相似款排序 |
| GET | `/api/dashboard/market-similar` | 市场相似款排序 |
| GET | `/api/dashboard/competitor-sales` | 竞店销量榜 |
| GET | `/api/dashboard/bra-clusters` | 同款簇数量、撞款风险 |
| GET | `/api/dashboard/price-bands` | 价格带分布 |

同款簇只使用已确认的“同款/同款（同商品不同主图）”记录；仅“高度相似”不并入同款簇，避免虚高拥挤度。

## 9. 备份与恢复

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/backup/export` | 导出当前运营全部私有数据 JSON |
| POST | `/api/backup/import` | 导入恢复，必须带 `confirm=true` |

规则：

- 只能导入当前 Token 对应的 `owner_id`；
- 不导出数据库凭证、Token、索引文件；
- 导入前校验版本和数据结构；
- 不覆盖其他运营数据；
- 恢复动作写操作日志。

## 10. 系统维护接口

这些接口只允许本机或管理员调用，不出现在普通运营页面：

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/admin/image-index/status` | 索引版本、图片数、失败数、进度 |
| POST | `/api/admin/image-index/build` | 启动分批建库 |
| POST | `/api/admin/image-index/validate` | 库图自查，Top1 精确命中验收 |
| POST | `/api/admin/image-index/activate` | 切换线上索引版本 |

建库为后台任务，接口只返回任务 ID，不在 HTTP 请求中完成几十万张编码。

## 11. 实施顺序

1. 鉴权、`/api/me`、系统状态、六张表。
2. 上新监控、竞品库、候选池、首屏。
3. 对标看板与评分。
4. 图片卡片墙、批量操作、导出备份。
5. Chinese-CLIP 整图单视角索引与检索。
6. 人工结构化判定。
7. 罩杯视角、融合权重标定。
8. 按错误类型决定是否增加 L4 精修。
