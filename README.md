# 天猫文胸选品工作台

四个模块，不多不少：**上新监控 · 市场竞品库 · 候选池 · 对标看板**。
前端单文件 HTML，后端 FastAPI，数据从现有 MySQL 直读，不搬库、不改原有业务表。

---

## 1. 跑起来（Windows）

```bat
:: 第一次：把配置模板复制成真实配置，填 MySQL 账号密码
copy config.yaml.example config.yaml

:: 之后每次都双击
run.cmd
```

`run.cmd` 会自动建虚拟环境、装依赖、起服务，并打开 http://127.0.0.1:8848/

手动方式等价于：

```bat
.venv\Scripts\python.exe -m pip install --index-url https://pypi.org/simple -r requirements.txt
.venv\Scripts\python.exe server.py
```

接口文档在 http://127.0.0.1:8848/api/docs

---

## 2. 多人隔离怎么配

**owner_id 由服务端根据 Token 推导，前端既不需要、也传不进来。**
请求体里带 `owner_id` 会直接 422，查询串里带会被 400 拦掉。

`config.yaml`：

```yaml
auth:
  tokens:
    - token: "第一个人的长随机串"
      owner_id: "u_op_a"
      display_name: "运营A"
    - token: "第二个人的长随机串"
      owner_id: "u_op_b"
      display_name: "运营B"
```

生成随机串：

```bat
.venv\Scripts\python.exe -c "import secrets;print(secrets.token_urlsafe(32))"
```

配好后刷新页面，点右上角「访问令牌」粘贴自己的 token。
每个人只看到自己候选池、关注夹、判定记录，选款策略不会互相泄露。

**单机试用**可以只配 `app.local_owner_id: "u_local"`，本机访问时自动用这个身份，不弹令牌框。
一旦配了 `auth.tokens`，建议把 `local_owner_id` 留空，避免留下免登录入口。

---

## 3. 数据从哪来

| 模块 | 读哪张表 | 说明 |
| --- | --- | --- |
| 上新监控 | `wanpan.jst_dwd_mall_item` | 按 `i_id` 去重，取首次出现日与最近更新日 |
| 市场竞品库 | `yingd.tb_comp_shop_goods`、`yingd.sc_market_rank`、`yingd.tb_search_goods` | 三张表 UNION 成统一卡片墙，图片只存 URL |
| 候选池 | `yingd.selection_candidates` | 自己库，带 owner_id |
| 对标看板 | 上面两者 + 判定记录 | 销量榜、价格带、同款簇、相似款排序 |

写操作只落在六张 `selection_` 私有表，原有业务表全程只 SELECT。

已确认的口径：

- **类目**：各来源都用 `包含"文胸"` 匹配。聚水潭用 `remark`（`文胸1 - 常规款` / `童装1 - 文胸 - （二阶段）` 等），竞店和搜索用 `keyword`，生意参谋用 `category_name`。
- **下架款**：聚水潭把停售款命名为 `下架xxx`，上新列表默认隐藏，筛选栏勾「含已下架」才显示。机会点扫描里也排除（老索引曾混进 1 条，`build_index.py` 已修，扫描侧另有兜底过滤）。
- **排查周期**：`下次排查日 = 最近采集日 + 15 天`，可改 `watch.check_interval_days`。
- **主图**：只存 URL，不下载入库。图片失效时前端降级成占位图。

### 聚水潭的时间字段（踩过坑，别再用 `dt` 判断上新）

`wanpan.jst_dwd_mall_item` 里有四个时间字段，含义完全不同：

| 字段 | 实际含义 | 能不能判断「上新」 |
| --- | --- | --- |
| `dt` | 数仓分区业务日期，**比实时滞后 2 天**，最大只到 T−2 | ❌ 用 `dt = today` 永远查不到，早期「今日上新」恒为 0 就是这个原因 |
| `created_at` | 每天 06:43 的 ETL 落地时间戳，**同一批全表同值** | ❌ 只能当「数据新鲜度」显示，区分不出具体哪天建款 |
| `created` | 聚水潭商品建款时间（varchar，SKU 逐行对齐） | ✅ 取 `MIN(created)`，这才是真正的上新时间 |
| `modified` | 聚水潭商品最后改动时间 | 用于「多久没动过」的排查 |

实测对应关系：`dt=12-02` 那批数据，`created_at=12-04 06:43`，里面商品的 `created` 是 `12-02～12-03`。所以三个字段两两差 1–2 天，混用必然错。

因此首屏的「近 N 天新上款」：
- 按 `DATE(MIN(created))` 落在窗口内统计，窗口默认 7 天（`watch.new_window_days`），不用「今天」——供应链不是每天建款，且数据 T+1 落地，用 today 必空
- 页面上同时显示「数据至 12-04 06:43」（`MAX(created_at)`），一眼能看出数据新不新

**款号也是脏的，要洗**：`i_id` 不是干净款号，949 个里 763 个带「产品明细…裸货价品牌标费包装袋」这类费用行尾巴，同一个款还会因包装规格（1件/1套/礼盒装）拆成多个 `i_id` / `name`。所以：

- 展示统一走 `clean_style_code()`，`MRHZ252C005红品(ZH8011)文胸1-常规款1套` → `MRHZ252C005`
- 统计去重按清洗后的款号，原始 `i_id` 留在 `style_code_raw` 里可追溯
- **`source_key` 永远保留原始 `i_id`**，因为索引、状态表、候选池都按它关联，洗了就对不上
- 实测近 7 天：按 `i_id` 数 118 条，按清洗款号去重后 **89 个款**（虚高 33%）


---

## 4. 七张私有表

在 `yingd` 库，用 `schema.sql` 建，全部带 `owner_id`：

| 表 | 作用 |
| --- | --- |
| `selection_new_product_states` | 爆款标记、已处理、备注 |
| `selection_watchlist` | 关注夹 + 下次排查日 |
| `selection_competitor_snapshots` | 价格/销量/主图快照，只追加 |
| `selection_similarity_judgements` | 检索分与同款判定结论，分开存 |
| `selection_candidates` | 候选池、评分、状态流转 |
| `selection_action_logs` | 操作流水，审计用 |
| `selection_opportunities` | 机会点识别结果，按 `run_id` 分批 |
| `selection_opportunity_verdicts` | 人工判定（同款/不同款），跨批次生效，用于修正标题档误判 |

重复执行 `schema.sql` 是安全的（都是 `CREATE TABLE IF NOT EXISTS`）。

---

## 5. 候选池的硬规则

转「跟款」时服务端强制校验，不满足返回 422：

1. **我的亮点**不能为空；
2. **差异化点**不能为空（这是最初的硬要求，防止盲目跟款）；
3. 可选：`scoring.require_judgement_for_follow: true` 时，还要求至少一条同款/高度相似判定记录。

状态流转只认这几条，别的组合一律拒绝：

```
pending → follow → launched
pending → drop
follow  → drop
drop    → pending
```

潜力分是五项 1–5 分按 `config.yaml` 权重加权，映射成 `follow / watch / avoid`。
**它是辅助判断，不替代人工决策**，接口返回里也带这句话。

---

## 6. 机会点识别（核心链路）

回答一个问题：**市场卖爆的款，我们店有没有？没有的话，聚水潭有没有现成能做的？**

```text
市场爆款（生意参谋 rank≤100 = 200 个 ∪ 竞店销量≥1000 = 948 个，合并 1,148 个）
  → 对我店已上架商品（ODS 9,915 张主图）求最高相似分
  → 对聚水潭在售可做款求 Top3 款号
  → 三档结论：已有同款 / 空白·可跟款 / 空白·需开发
```

**2026-12-08 最新结果**（索引 `dinov2-pm-20261208` 16,005 张，
阈值 same **0.94** / similar 0.80 / jst_min 0.80）：

| 环节 | 数量 |
| --- | --- |
| 市场爆款 | 1,068 |
| 疑似同款 | **161** |
| 空白·可跟款 | **864** |
| 空白·需开发 | **43** |
| 合计 | 1,068 |

> **索引用的是 DINOv2-base 整图 768 维，patch 平均池化，不是 CLIP、也不切分区。**
>
> 为什么换掉 CLIP：CLIP 是图文对齐训练，整图会被模特脸、背景、营销文案带偏，
> 所以之前要靠人工切四区来救。DINOv2 是自监督训练，产品主体会自然突出，整图就够。
>
> 为什么要 patch 平均而不是 CLS：CLS 是一个全局向量，会被最显著的区域（人脸、大字）主导。
> DINOv2 输出 16×16=256 个 patch token，平均后任何一块都压不过其他块。
> 21 对金标准实测 AUC **0.917 → 0.976**，不同款最高分从 0.9148 压到 0.8686。
> 注意是「全部 patch 平均」最好，不是「只取中心」——只取中心会切掉边缘产品细节。
>
> **阈值必须和索引口径配套**：这套值改过 9 轮（0.86 → 0.92 → 0.90 → 0.92 → 0.95 → 0.94 → 0.88 → 0.87 → 0.94），
> 每次换模型或换编码方式都要重定，别再凭手感调。现在的 0.87 来自运营亲手判的 21 条：
> 准确率 86.4% / precision 86.7% / recall 68.4%（59 条判定时重算）。
> 注：0.87 那版是同批 21 条旧尺度样本算出来的，判了 59 条后发现太松（准确率只有 45.8%），已收紧。
>
> **校准机制**：页面「校准」视图里，算法分层抽样、运营点同款/不同款，
> `GET /api/calib/summary` 会**实时用当前索引重算分数**再扫阈值曲线。
> 换任何模型都自动适配，不存在"读了旧分"的问题。
>
> 完整推导见 `opportunity_design.md` 第 7.10 至 7.16 节。



- 入口：**对标看板 → 机会点识别**，也支持直接访问 `#opp`
- 两个视图切换：**按档位**（已有同款 / 可跟款 / 需开发）和 **按店铺看缺口**
- 排序默认按「我店相似分」高→低，可切成优先级 / 聚水潭相似分 / 市场销量 / 榜单排名 / 近邻数
- 每行左侧是市场款，中间是我店最像的款，右侧是聚水潭
- **右栏是「我店在做的款 · 聚水潭款号」优先**：中栏我店款能对上聚水潭款号时，右栏直接显示这个款号
  （「我店在售的就是这个货源，直接查库存/补单」）；对不上才退回「市场款 → 聚水潭候选」。
  款号靠字母数字段精确匹配，精度 100%、覆盖 1%，**不拿图分去猜**
- **两栏都显示 Top5**：主图下方是横向小图带（62px + 分数）
- 分数够高却被降级的会打「分数高·近邻密」——那是我店有一批几乎同样高的款，
  可能是同一款开多个链接，也可能只是同风格仿款
- 「标题重名·待确认 N」只是**筛选入口**，不参与任何自动判定
- 结果按 `run_id` 落库；深链支持 `#opp?title_flag=suspected&sort=own_score_desc`

### 按店铺看缺口（2026-12-06 新增）

回答「这个店上了哪些款、我店做了没有」。`GET /api/market/shop-gap` 按竞店聚合：

| 竞店 | 在卖 | 我店已有 | 缺口 |
| --- | --- | --- | --- |
| 都市丽人官方旗舰店 | 129 | 5 | 124（96%） |
| SecertWorld秘密世界 | 121 | 1 | 120（99%） |
| 草本初色官方旗舰店 | 91 | 3 | 88（97%） |
| luckmeey幸棉官方旗舰店 | 63 | 0 | 63（100%） |
| 六只兔子旗舰店 | 56 | 0 | 56（100%） |

91 个店合计对标 1,032 款，我店只有 61 个同款，**整体缺口 94%**。点「看这 N 个」按店铺筛明细
（后端用 `opportunity_type=not_covered` 这个虚拟档，只返回我店没同款的）。

口径是最近一次扫描的爆款池（榜单前 100 ∪ 竞店销量≥1000），**不是这些店的全部货盘**。
要看某店完整货盘，去「市场竞品库」模块。

### 我店比对范围（2026-12-06 新增）

顶部「我店范围」可以勾选哪些店参与「我店有没有同款」的比对，改完立即重扫。

默认 **只放 `miiow猫人官方旗舰店`**（运营要求「先依照猫人官旗店的来，古今和欧迪芬这些店先不放」）。
逐个店推进比一次铺 6 个店稳，同款判定也不会被跨品牌铺货稀释。

| 我店范围 | 池子 | 已有同款 | 可跟款 | 需开发 |
| --- | --- | --- | --- | --- |
| 全部 6 个店 | 9,915 | 65 | 722 | 249 |
| **仅猫人官方旗舰店** | **2,330** | **52** | **733** | **251** |

缩到 1 个店后同款只少了 13 个 —— 说明市场爆款里被跟的绝大多数本来就是猫人官旗的货。
反过来看：**猫人官旗对 1,063 个市场爆款只有 51 个有同款，缺口 95%**。

一个必须注意的坑：**竞品采集会抓到我店自己的商品**（comp 池里有 `miiow猫人官方旗舰店` 19 条、
`欧迪芬官方旗舰店` 8 条）。自己跟自己比必然判同款，会把数字虚高。扫描时已按**店铺全名精确**排除
（`MiiOW猫人内衣旗舰店` 是竞店，和 `miiow猫人官方旗舰店` 不是一家，按品牌模糊排除会误杀竞店）。

设计口径、判定矩阵、优先级公式、**阈值校准的坏消息**见 **`opportunity_design.md`**。
一句话版本：分档只认图分 + 近邻间隔，标题完全不参与判定；三档全出不隐藏，只影响排序和计数。

**前置条件：索引必须包含 `ods` 来源**，否则扫描接口返回 503 `INDEX_INCOMPLETE`：

```bat
.venv\Scripts\python.exe build_index.py --source jst,comp,rank,search,ods --activate
```

## 7. 以图搜款：排序是主输出，判定是标签

两条线共用一套向量，只交换「谁当查询图」：

| 场景 | 查询图 | 底库 |
| --- | --- | --- |
| 我的款有没有被跟 | 我的款主图 | 竞店全部文胸主图 |
| 竞店新款像我哪个款 | 竞店款主图 | 我店铺全部文胸主图 |
| 竞店之间找同款簇 | 某个竞店款 | 其余竞店主图 |

- **排序**：按 `score_fused` 降序，三视角分（整图/本体/罩杯）分开显示。
- **判定**（同款/高度相似/不相似/无法判断）是每行的标签，**默认不过滤**。模型判错时不能把你真正想看的款藏掉。
- 分数和结论存不同字段，改判定规则只重算标签，排序结果不变。

### 建索引（16,005 张 / 约 90 分钟 / 49MB）

当前索引：`dinov2-pm-20261208`，16,005 条，768 维，DINOv2 整图 + patch 平均池化。
闸门后入库 14,342 张（重复 442、无效 166、下载失败 1）。
上一版横排口径备份在 `image_index_striplackup_20261206/`，可直接回滚。

```bat
:: 先看能收到多少图，不下载不编码
.venv\Scripts\python.exe build_index.py --dry-run --limit 50

:: 小批量试跑，确认耗时和内存
.venv\Scripts\python.exe build_index.py --limit 200

:: 全量（写入 staging，确认后再 --activate；支持 --shard 断点续跑）
.venv\Scripts\python.exe build_index.py --activate --batch 16 --workers 8
```

需要先装模型依赖（约 600MB，首次会下载模型）。国内直连 huggingface.co 不通，先设镜像：

```bat
set HF_ENDPOINT=https://hf-mirror.com
.venv\Scripts\python.exe -m pip install torch transformers
```

Windows 上 `import torch` 报 `[WinError 126] c10.dll` 是缺 VC++ 运行库，
装 `winget install Microsoft.VCRedist.2015+.x64` 即可，不用重装 torch。

**索引没建好时，检索接口返回 503 `INDEX_NOT_READY`，不会返回伪造分数。**
这是刻意的：假分数比没分数更坏。

图片闸门会拦掉 2×2 透明占位图和纯色图（最小边 < 100 或方差 < 12）。
聚水潭图片路径里带中文，脚本已做 URL 转义，否则 urllib 会报 `UnicodeEncodeError`。

---

## 8. 备份与恢复

```text
GET  /api/backup/export              导出当前运营全部私有数据 JSON
POST /api/backup/import?confirm=true 恢复，只写当前 Token 对应的 owner
```

导出不含数据库凭证、Token、索引文件。恢复用 `REPLACE INTO`，不会碰到别人的数据。

---

## 9. 文件清单

| 文件 | 说明 |
| --- | --- |
| `index.html` | 全部前端，单文件、零外链、内联 SVG 图标 |
| `server.py` | FastAPI 服务，鉴权 / 隔离 / 全部接口 |
| `config.yaml.example` | 配置模板 |
| `requirements.txt` | 运行依赖 |
| `run.cmd` | 一键启动 |
| `schema.sql` | 私有表建表语句（七张，含机会点表） |
| `build_index.py` | 图片向量索引建库与自查 |
| `calibrate_thresholds.py` | 用人工确认的标定集验 same/similar 阈值，输出 `calibration/threshold_report.json` |
| `bench_multiview.py` | 多视角裁剪有效性实验（结论：无净收益，别用） |
| `bench_title.py` | 标题匹配算法对比 Dice / Jaccard / TF-IDF（结论：换算法没收益） |
| `export_review.py` | 把「疑似漏判」导成单文件 HTML 核对表（图片内联、可离线、可勾选后回传结论） |
| `review/` | 核对表产物与图片缓存 |
| `bench_encode.py` | 编码性能基准（加载、单张耗时、峰值内存） |
| `opportunity_design.md` | 机会点三层漏斗、判定矩阵、阈值校准结论与能力边界 |
| `inspect_schema.py` | 只读表结构检查（查 information_schema） |
| `api_spec.md` | 接口清单与错误码 |
| `schema_mapping.md` | 字段映射、发现的坑、待确认项 |
| `image_search_integration.md` | 检索管线、容量估算、建库顺序 |
| `prompts/bra_similarity_prompt.txt` | SPU 同款判定规则原文 |

---

## 10. 排错

| 现象 | 原因与处理 |
| --- | --- |
| 页面弹「访问令牌」 | 没配 token 也没配 `local_owner_id`。二选一补上 |
| 401 `INVALID_TOKEN` | token 和 `config.yaml` 里的不一致，改了要重启服务 |
| 503 `DB_UNAVAILABLE` | 账号密码/网络/白名单问题，看服务端控制台的具体错误码 |
| 503 `INDEX_NOT_READY` | 索引还没建，先跑 `build_index.py` |
| 503 `READ_ONLY` | `app.read_only: true`，改成 false 再重启 |
| 涨速一直为 0 | 竞店表要有同一商品跨两天的记录，且销量值真的变了才算出涨速，页面会说明具体卡在哪 |
| 淘宝搜索来源没有商品名 | 该表本身没有商品名和商品 ID，只能用「店铺 + 图片哈希」做临时身份 |
| 中文乱码 | 用 `run.cmd` 启动（已设 `chcp 65001` + `PYTHONUTF8=1`），不要用系统默认编码的 cmd |
| `import torch` 报 `[WinError 126] c10.dll` | 缺 VC++ 运行库，`winget install Microsoft.VCRedist.2015+.x64` |
| 建索引卡在下载模型 | huggingface.co 直连不通，设 `HF_ENDPOINT=https://hf-mirror.com` |
| 机会点里「已有同款」判得不准 | 分档只认图分 + 近邻间隔，标题不参与。若仍误判，点卡片上的「其实是不同款」，判定会永久生效，下次扫描直接当机会点 |
| 显示 97% 却标「可跟款」 | 正常。分数过线但我店有一批同样高的款（近邻间隔 <0.02），页面会同时打「分数高·近邻密」，看一眼对比图再定 |
| 我店款对不上聚水潭款号 | 我店 72% 的文胸商品没填 `c_outer_id`，款号精确匹配覆盖率只有 1%，对不上不代表没货。用「看我店款的市场同款」或直接按款号去聚水潭翻 |
| 「需开发」一档特别多 | 聚水潭文胸款 988 个里只有 297 个有主图能参与比对，判「需开发」多半是缺图查不到货源，不是真没货 |
| 扫描结果里有重复款 | 榜单表和竞店表是两套 item_id（实测重合 0 个），已按图片相似度 >0.975 合并，阈值可调 `opportunity.dedup_threshold` |
| 想换更大的视觉模型提准 | 已验过，没用。large-patch14 净收益 −0.0151，瓶颈在「整店同一套拍摄风格」而不是模型容量，见 `opportunity_design.md` 第 7 节 |
| 为什么从 CLIP 换成 DINOv2 | CLIP 是图文对齐训练，整图会被模特脸/背景/文案带偏，之前要靠人工切四区救。DINOv2 自监督，产品主体自然突出，整图 + patch 平均即可，AUC 0.787 → 0.976，见 7.16 |
| 「今日上新」永远是 0 | 用错时间字段了。`dt` 是分区日期，滞后 2 天；判断上新要用 `created`（详见上面的时间字段表） |
| 我店最像的款看着不像 | ①我店 2,330 款里「小胸聚拢无痕」高度同质化，Top1 与 Top5 分差只有 0.6%–1.7%，Top1 不一定是那件货——点卡片上「对比我店 N 个候选」看大图自己挑；②营销海报类主图（带代言人/大字）靠视觉相似度匹配不到，只能人工判断；③如果是童装品牌或 200 元以上的店，那是对标池生态位不对，不是算法问题 |
| 聚水潭款号又长又乱 / 同款出现多次 | `i_id` 是 SKU 级编码，`clean_style_code()` 负责洗；去重按洗后的款号，原始值在 `style_code_raw` |

---

## 私有仓库说明（GitHub）

- 仓库：`yaya123-web/bra-image-similarity-workbench`（私有）。
- 真实配置 `config.yaml`、数据库/SSH 口令、`.venv`、模型权重、图片索引、缓存与业务 CSV 均不入库；只保留 `config.yaml.example` 模板。
- `dl_ckpt.py` / `remote_exec.py` 的 SSH 连接参数已改为从环境变量读取：`WORK_SSH_HOST` / `WORK_SSH_USER` / `WORK_SSH_PASSWORD`。需要时先在本机设置这三个变量。
- 克隆后按上面「跑起来」复制模板并填写本机配置即可；已有图片索引和微调权重需要按脚本重新生成或从本机原目录复制。
