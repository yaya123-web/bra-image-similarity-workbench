-- 天猫文胸选品工作台 · 工作台私有表
-- 目标数据库：MySQL 8.0+，yingd
-- 本脚本只新增 selection_ 工作台私有表，不修改 bi_tmp / wanpan / yingd 中现有业务表。
-- 应用账号需要：SELECT / INSERT / UPDATE / DELETE，以及本脚本涉及表的建表权限。

SET NAMES utf8mb4;

CREATE TABLE IF NOT EXISTS `selection_new_product_states` (
  `id` BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '主键',
  `owner_id` VARCHAR(64) NOT NULL COMMENT '运营归属，由服务端Token推导',
  `style_code` VARCHAR(128) NOT NULL COMMENT '款号/款式编码',
  `source_key` VARCHAR(191) NOT NULL COMMENT '来源行唯一键',
  `update_dt` DATE NULL COMMENT '抓取/归档日期',
  `is_hit` TINYINT(1) NOT NULL DEFAULT 0 COMMENT '是否爆款',
  `is_processed` TINYINT(1) NOT NULL DEFAULT 0 COMMENT '是否已处理',
  `note` VARCHAR(500) NULL COMMENT '备注',
  `created_at` DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  `updated_at` DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_owner_style` (`owner_id`, `style_code`),
  KEY `idx_owner_processed` (`owner_id`, `is_processed`),
  KEY `idx_owner_update_dt` (`owner_id`, `update_dt`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='上新监控：爆款标记与处理状态';

CREATE TABLE IF NOT EXISTS `selection_watchlist` (
  `id` BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '主键',
  `owner_id` VARCHAR(64) NOT NULL COMMENT '运营归属，由服务端Token推导',
  `source_type` VARCHAR(32) NOT NULL COMMENT 'jst/comp/rank/search/ods',
  `source_key` VARCHAR(191) NOT NULL COMMENT '来源商品唯一键；无商品ID时用图片内容哈希',
  `item_id` VARCHAR(64) NULL COMMENT '商品ID',
  `style_code` VARCHAR(128) NULL COMMENT '款号，仅聚水潭等有款号来源',
  `image_key` CHAR(64) NULL COMMENT '图片内容SHA-256，淘宝搜索临时身份键',
  `item_url` VARCHAR(1000) NULL COMMENT '商品链接，缺失时为空',
  `shop_name` VARCHAR(255) NULL COMMENT '店铺名称',
  `img_url` VARCHAR(1000) NULL COMMENT '主图URL，只存链接不存图片',
  `category_name` VARCHAR(255) NULL COMMENT '类目名称或完整路径',
  `current_price` DECIMAL(10,2) NULL COMMENT '最近一次价格',
  `current_sales` INT NULL COMMENT '最近一次销量',
  `last_collected_at` DATE NULL COMMENT '最近采集日期',
  `next_check_date` DATE NULL COMMENT '下次排查日期',
  `status` VARCHAR(32) NOT NULL DEFAULT 'active' COMMENT 'active/paused',
  `created_at` DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  `updated_at` DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_owner_source_item` (`owner_id`, `source_type`, `source_key`),
  KEY `idx_owner_next_check` (`owner_id`, `status`, `next_check_date`),
  KEY `idx_owner_shop` (`owner_id`, `shop_name`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='运营私有竞品关注清单';

CREATE TABLE IF NOT EXISTS `selection_competitor_snapshots` (
  `id` BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '主键',
  `owner_id` VARCHAR(64) NOT NULL COMMENT '运营归属，由服务端Token推导',
  `watch_id` BIGINT UNSIGNED NOT NULL COMMENT '关注清单ID',
  `source_type` VARCHAR(32) NOT NULL,
  `source_key` VARCHAR(191) NOT NULL,
  `item_id` VARCHAR(64) NULL,
  `price` DECIMAL(10,2) NULL COMMENT '快照价格',
  `sales_num` INT NULL COMMENT '快照销量',
  `pay_buyers` INT NULL COMMENT '快照支付买家数',
  `img_url` VARCHAR(1000) NULL COMMENT '快照主图URL',
  `image_hash` CHAR(64) NULL COMMENT '快照图片内容哈希',
  `collected_at` DATETIME NOT NULL COMMENT '实际采集时间',
  `created_at` DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  KEY `idx_owner_watch_time` (`owner_id`, `watch_id`, `collected_at`),
  KEY `idx_owner_item_time` (`owner_id`, `source_type`, `source_key`, `collected_at`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='竞品排查快照，只追加不覆盖';

CREATE TABLE IF NOT EXISTS `selection_similarity_judgements` (
  `id` BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '主键',
  `owner_id` VARCHAR(64) NOT NULL COMMENT '运营归属，由服务端Token推导',
  `base_source_type` VARCHAR(32) NOT NULL COMMENT '基准商品来源',
  `base_source_key` VARCHAR(191) NOT NULL COMMENT '基准商品唯一键',
  `base_item_id` VARCHAR(64) NULL COMMENT '基准商品ID',
  `base_style_code` VARCHAR(128) NULL COMMENT '基准款号',
  `base_img_url` VARCHAR(1000) NOT NULL COMMENT '基准主图URL',
  `target_source_type` VARCHAR(32) NOT NULL COMMENT '待比较商品来源',
  `target_source_key` VARCHAR(191) NOT NULL COMMENT '待比较商品唯一键',
  `target_item_id` VARCHAR(64) NULL COMMENT '待比较商品ID',
  `target_style_code` VARCHAR(128) NULL COMMENT '待比较款号',
  `target_img_url` VARCHAR(1000) NOT NULL COMMENT '待比较主图URL',
  `retrieval_rank` INT UNSIGNED NULL COMMENT '召回排名',
  `score_whole` DECIMAL(6,4) NULL COMMENT '整图相似分',
  `score_body` DECIMAL(6,4) NULL COMMENT '本体相似分',
  `score_cup` DECIMAL(6,4) NULL COMMENT '罩杯区相似分',
  `score_fused` DECIMAL(6,4) NULL COMMENT '融合相似分，不等于同款结论',
  `view_hits` TINYINT UNSIGNED NULL COMMENT '命中视角数',
  `best_view` VARCHAR(16) NULL COMMENT '代表视角',
  `conclusion` VARCHAR(32) NULL COMMENT '同款/同款（同商品不同主图）/高度相似/不相似/无法判断',
  `confidence` TINYINT UNSIGNED NULL COMMENT '置信度0-100',
  `dimensions_json` JSON NULL COMMENT '杯型/钢圈/背型/肩带/花纹逐维判定',
  `key_difference` VARCHAR(500) NULL COMMENT '关键差异',
  `reason` VARCHAR(500) NULL COMMENT '一句话理由',
  `judged_by` VARCHAR(16) NOT NULL DEFAULT 'manual' COMMENT 'manual/ai',
  `model_name` VARCHAR(100) NULL COMMENT '判定模型名',
  `preprocess_version` VARCHAR(50) NULL COMMENT '预处理版本',
  `prompt_version` VARCHAR(50) NULL COMMENT '判定提示词版本',
  `created_at` DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  `updated_at` DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  KEY `idx_owner_base` (`owner_id`, `base_source_type`, `base_source_key`),
  KEY `idx_owner_target` (`owner_id`, `target_source_type`, `target_source_key`),
  KEY `idx_owner_created` (`owner_id`, `created_at`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='SPU同款判定记录，不把相似分直接当结论';

CREATE TABLE IF NOT EXISTS `selection_opportunity_verdicts` (
  `id` BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '主键',
  `owner_id` VARCHAR(64) NOT NULL COMMENT '运营归属，由服务端Token推导',
  `source_type` VARCHAR(32) NOT NULL COMMENT '市场商品来源 comp/rank/search',
  `source_key` VARCHAR(191) NOT NULL COMMENT '市场商品唯一键',
  `verdict` VARCHAR(16) NOT NULL COMMENT 'same=人工确认已有同款；diff=人工确认是不同款（应算机会点）',
  `note` VARCHAR(255) NULL COMMENT '人工备注',
  `created_at` DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  `updated_at` DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_owner_item` (`owner_id`, `source_type`, `source_key`),
  KEY `idx_owner_verdict` (`owner_id`, `verdict`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='机会点人工判定，跨扫描批次永久生效；用于修正标题/融合档的误判';


CREATE TABLE IF NOT EXISTS `selection_candidates` (
  `id` BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '主键',
  `owner_id` VARCHAR(64) NOT NULL COMMENT '运营归属，由服务端Token推导',
  `candidate_code` CHAR(36) NOT NULL COMMENT '候选池业务ID',
  `source_type` VARCHAR(32) NOT NULL COMMENT 'own/comp/rank/search/ods',
  `source_key` VARCHAR(191) NOT NULL COMMENT '来源商品唯一键',
  `item_id` VARCHAR(64) NULL COMMENT '商品ID',
  `style_code` VARCHAR(128) NULL COMMENT '款号',
  `product_name` VARCHAR(500) NULL COMMENT '商品名称',
  `image_url` VARCHAR(1000) NULL COMMENT '主图URL',
  `highlight` VARCHAR(500) NULL COMMENT '我的亮点',
  `differentiation` VARCHAR(1000) NULL COMMENT '差异化点，转跟款时必填',
  `similarity_type` VARCHAR(32) NULL COMMENT '高相似/局部相似/元素参考',
  `is_no_return` TINYINT(1) NOT NULL DEFAULT 0 COMMENT '不做回号',
  `status` VARCHAR(32) NOT NULL DEFAULT 'pending' COMMENT 'pending/follow/drop/launched',
  `score_growth` TINYINT UNSIGNED NULL COMMENT '涨速1-5',
  `score_sales` TINYINT UNSIGNED NULL COMMENT '销量1-5',
  `score_price` TINYINT UNSIGNED NULL COMMENT '价格带1-5',
  `score_similarity` TINYINT UNSIGNED NULL COMMENT '相似度1-5',
  `score_competition` TINYINT UNSIGNED NULL COMMENT '竞争度1-5，分越高竞争越低',
  `potential_score` DECIMAL(5,2) NULL COMMENT '五项加权潜力分',
  `recommendation` VARCHAR(16) NULL COMMENT 'follow/watch/avoid',
  `decision_reason` VARCHAR(500) NULL COMMENT '决策原因',
  `judgement_id` BIGINT UNSIGNED NULL COMMENT '关联的同款判定记录',
  `created_at` DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  `updated_at` DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_owner_candidate_code` (`owner_id`, `candidate_code`),
  UNIQUE KEY `uk_owner_source_item` (`owner_id`, `source_type`, `source_key`),
  KEY `idx_owner_status` (`owner_id`, `status`),
  KEY `idx_owner_score` (`owner_id`, `potential_score`),
  KEY `idx_owner_judgement` (`owner_id`, `judgement_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='候选池与选品决策';

CREATE TABLE IF NOT EXISTS `selection_action_logs` (
  `id` BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '主键',
  `owner_id` VARCHAR(64) NOT NULL COMMENT '操作人归属',
  `action_type` VARCHAR(32) NOT NULL COMMENT 'import/check/snapshot/status/score/export/restore',
  `target_type` VARCHAR(32) NOT NULL COMMENT 'new_product/watchlist/candidate/batch',
  `target_id` VARCHAR(64) NULL COMMENT '目标业务ID',
  `from_value` VARCHAR(255) NULL COMMENT '变更前',
  `to_value` VARCHAR(255) NULL COMMENT '变更后',
  `detail_json` JSON NULL COMMENT '批次、成功失败数等补充信息',
  `request_id` CHAR(36) NULL COMMENT '请求追踪ID',
  `created_at` DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  KEY `idx_owner_created` (`owner_id`, `created_at`),
  KEY `idx_owner_target` (`owner_id`, `target_type`, `target_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='运营操作流水，只追加不覆盖';

-- ---------------------------------------------------------------------------
-- 机会点识别：市场爆款 → 自己店已上架 → 聚水潭可做款，三层漏斗的结果落库
-- 一次扫描一个 run_id，默认只展示最近一次；保留历史便于对比"新增了哪些机会"
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS `selection_opportunities` (
  `id` BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  `owner_id` VARCHAR(64) NOT NULL COMMENT '运营归属，由服务端Token推导',
  `run_id` VARCHAR(64) NOT NULL COMMENT '扫描批次，scan_20261204_1315',
  `market_source_type` VARCHAR(32) NOT NULL COMMENT 'comp/rank/search',
  `market_source_key` VARCHAR(191) NOT NULL COMMENT '市场商品唯一键',
  `market_item_id` VARCHAR(64) NULL,
  `market_shop_name` VARCHAR(255) NULL,
  `market_title` VARCHAR(500) NULL,
  `market_img_url` VARCHAR(1000) NULL,
  `market_price` DECIMAL(10,2) NULL,
  `market_sales` INT NULL,
  `market_rank_no` INT NULL COMMENT '生意参谋排名，竞店来源为空',
  `hot_reason` VARCHAR(32) NULL COMMENT 'rank_top/sales_high/both，为什么算爆款',
  `own_best_source_key` VARCHAR(191) NULL COMMENT '自己店最像的商品',
  `own_best_item_id` VARCHAR(64) NULL,
  `own_best_title` VARCHAR(500) NULL,
  `own_best_img_url` VARCHAR(1000) NULL,
  `own_best_score` DECIMAL(6,4) NULL COMMENT '与自己店的最高相似分，只用于排序不等于同款',
  `match_level` VARCHAR(16) NULL COMMENT 'same/similar/none 三档',
  `covered_by` VARCHAR(8) NULL COMMENT '判定依据：image=图分过线，title=标题强信号，blend=图+标题融合',
  `own_top_json` JSON NULL COMMENT '我店最近邻 TopN，用来看"一堆都像"还是"只有一个像"',
  `own_near_n` INT NULL COMMENT 'TopN 里过 same 阈值的个数，越高越可能是真同款',
  `own_title_score` DECIMAL(6,4) NULL COMMENT '图分Top20里标题最像那条的Dice分，防模特图/平铺图误判',
  `own_title_flag` VARCHAR(16) NULL COMMENT 'title_suspect=图不像但标题像，需复核；both_agree=图和标题指向同一条',
  `own_title_json` JSON NULL COMMENT '标题最像的那条：source_key/title/img_url/score',
  `jst_best_style_code` VARCHAR(128) NULL COMMENT '聚水潭最像的可做款号',
  `jst_best_img_url` VARCHAR(1000) NULL,
  `jst_best_score` DECIMAL(6,4) NULL,
  `jst_top_json` JSON NULL COMMENT '聚水潭 Top3 款号与分数',
  `opportunity_type` VARCHAR(32) NOT NULL COMMENT 'already_covered/blank_can_follow/blank_need_develop',
  `priority_score` DECIMAL(6,2) NULL COMMENT '优先级=市场热度×机会系数',
  `status` VARCHAR(16) NOT NULL DEFAULT 'new' COMMENT 'new/confirmed/following/dropped',
  `note` VARCHAR(500) NULL,
  `created_at` DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  `updated_at` DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_owner_run_market` (`owner_id`, `run_id`, `market_source_type`, `market_source_key`),
  KEY `idx_owner_run_type` (`owner_id`, `run_id`, `opportunity_type`),
  KEY `idx_owner_ownbest` (`owner_id`, `own_best_score`),
  KEY `idx_owner_status` (`owner_id`, `status`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='机会点识别结果：三层漏斗落库';

-- ---------------------------------------------------------------------------
-- 我店款 → 聚水潭款号 映射
-- 运营原话：「我店里在做的款在聚水潭是能找到款号的」
--
-- 两套编码不是一个体系，字符串硬匹配验过：1,693 个我店款号只命中 1 个。
-- 但把款号切成字母数字段后，聚水潭 i_id 的前缀段常常就是我店款号：
--     聚水潭 OB5DYT0396细肩带产品明细1件裸货价…  ←  我店 OB5DYT0396
--     聚水潭 LS3072迪雅特产品明细1件裸货价…      ←  我店 LS-DYT-LS3072-ZHQ
-- 按「token 精确相等 + 同品牌」匹配，精度 100%（19/19 人工核对全是同一货源），
-- 但覆盖率只有 1.0%（17/1693）——我店 72% 的文胸商品连 c_outer_id 都没填。
-- 所以这张表是「有就显示，没有留空」，不拿图分去硬猜款号。
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS `selection_own_style_map` (
  `id` BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  `owner_id` VARCHAR(64) NOT NULL COMMENT '运营归属，由服务端Token推导',
  `own_source_key` VARCHAR(191) NOT NULL COMMENT '我店 product_id',
  `own_style_code` VARCHAR(191) NULL COMMENT '我店商家编码 c_outer_id',
  `own_title` VARCHAR(500) NULL,
  `own_img_url` VARCHAR(1000) NULL,
  `own_shop_name` VARCHAR(128) NULL COMMENT '我店店铺名',
  `jst_style_code` VARCHAR(128) NOT NULL COMMENT '聚水潭款号 i_id，已截成纯字母数字段',
  `jst_raw_code` VARCHAR(255) NULL COMMENT '聚水潭原始 i_id（带产品明细中文后缀）',
  `jst_name` VARCHAR(255) NULL COMMENT '聚水潭品名',
  `jst_brand` VARCHAR(64) NULL,
  `jst_img_url` VARCHAR(1000) NULL,
  `match_by` VARCHAR(16) NOT NULL COMMENT 'token=款号字母数字段精确相等；manual=人工指定',
  `match_token` VARCHAR(64) NULL COMMENT '命中的那个 token，便于运营核对',
  `updated_at` DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_owner_own_jst` (`owner_id`, `own_source_key`, `jst_style_code`),
  KEY `idx_owner_own` (`owner_id`, `own_source_key`),
  KEY `idx_owner_jst` (`owner_id`, `jst_style_code`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='我店款 → 聚水潭款号映射';

-- ---------------------------------------------------------------------------
-- 校准样本：算法抽样 → 运营判定 → 自动反推阈值
-- 运营 2026-12-07 要求：「你每次可以做的时候给我几个测试，我来判断，
-- 这样你的判断凭据才会准确」。这是整套阈值校准的唯一可信来源。
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS `selection_calib_pairs` (
  `id` BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  `owner_id` VARCHAR(64) NOT NULL COMMENT '运营归属，由服务端Token推导',
  `pair_key` VARCHAR(191) NOT NULL COMMENT '稳定标识 market_type:market_key|own_key',
  `run_id` VARCHAR(64) NULL COMMENT '抽样时的批次',
  `market_source_type` VARCHAR(32) NULL,
  `market_source_key` VARCHAR(191) NULL,
  `market_title` VARCHAR(500) NULL,
  `market_img_url` VARCHAR(1000) NULL,
  `market_shop_name` VARCHAR(128) NULL,
  `own_source_key` VARCHAR(191) NULL,
  `own_title` VARCHAR(500) NULL,
  `own_img_url` VARCHAR(1000) NULL,
  `score` DECIMAL(6,4) NULL COMMENT '综合分（结构4 : 纹理6）',
  `clip_score` DECIMAL(6,4) NULL COMMENT '纯结构分，便于事后拆开看',
  `tex_score` DECIMAL(6,4) NULL COMMENT '纹理分',
  `verdict` VARCHAR(16) NULL COMMENT 'same=确认同款；diff=确认不同款；NULL=未判',
  `note` VARCHAR(255) NULL,
  `judged_at` DATETIME NULL,
  `created_at` DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_owner_pair` (`owner_id`, `pair_key`),
  KEY `idx_owner_verdict` (`owner_id`, `verdict`),
  KEY `idx_owner_score` (`owner_id`, `score`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='人工校准样本与判定';
