// 相似度优化面板（离线数据版，不请求后端）
// 用于工作台展示当前训练准入、可提升项与冻结边界。
const SIM_OPT_DATA = {
  status: "MODEL_EXPERIMENTS_FROZEN",
  mainReadyGroups: 0,
  funnel: {
    groups: 18,
    pairs: 122,
    confirmedPairs: 24,
    mappingPairPassRate: 0.1967,
    dualLabelConfirmedGroups: 3,
    dualLabelGroupYield: 0.1667,
    identityAuditedGroups: 3,
    identityPassedGroups: 0,
    identityPassRate: 0
  },
  rules: [
    { name: "图片映射精确核验", status: "已建立", note: "item_id+img_url 与 i_id+pic 双端精确匹配；URL 差异进人工确认，不自动升级。" },
    { name: "商品身份审计", status: "当前瓶颈", note: "品牌/标题/款号/raw_id/i_id/跨组复用必须一致；前三组双标签候选全部失败。" },
    { name: "款号命名规则", status: "已接受", note: "产品明细前的款号是真款号；产品明细1/2/3 是同款 SKU/件数变体。" },
    { name: "颜色与结构", status: "已接受", note: "颜色差异不构成 diff；细肩带 vs 宽肩带属于结构差异，可支持 diff。" },
    { name: "ROI 准入链", status: "冻结", note: "身份审计通过后才允许 ROI 标注；复核与 coverage audit 通过后才申请提特征。" }
  ],
  trainingLayers: [
    {
      layer: "可研究，但不能直接训练",
      level: "research",
      items: [
        { name: "原图特征 baseline", source: "own v1 / JST v1 baseline", why: "可作为对照基线，衡量结构 ROI 是否真的提升。", use: "仅实验设计参考" },
        { name: "人工结构规则", source: "细肩带/宽肩带、杯型、领口、下扒", why: "可作为难例解释和人工复核规则，不是可训练特征。", use: "规则与标注先验" }
      ]
    },
    {
      layer: "规则验证数据，不进主实验",
      level: "validation",
      items: [
        { name: "G0019", source: "款式/颜色实例规则验证", why: "coverage 候选通过但 clean ROI=0，主实验不准入。", use: "规则验证" },
        { name: "G0002", source: "实例标注与 coverage audit", why: "双端点可用 10 对，但只有一个商品组，不能支撑跨组泛化。", use: "审计样本" },
        { name: "h2Ex / 01dRsx 人工规则", source: "用户人工确认", why: "款号规则和肩带结构规则可用于标注，但对应组未通过身份准入。", use: "人工证据" }
      ]
    },
    {
      layer: "冻结，禁止训练",
      level: "frozen",
      items: [
        { name: "VOYG / AzsZdTc / NQVt / 01dRsx", source: "身份审计失败组", why: "图片映射通过但商品身份或结构冲突，不能进入 ROI 或训练。", use: "禁止" },
        { name: "所有新 ROI 特征", source: "ROI 特征提取", why: "尚未获得单独放行。", use: "禁止" },
        { name: "阈值调整 / 效果评估", source: "模型实验", why: "主实验 ready 商品组=0，冻结。", use: "禁止" }
      ]
    }
  ],
  optimizations: [
    { title: "先扩大独立双标签商品组", detail: "当前瓶颈不是 ROI 标注能力，而是身份清晰、映射可信、same/diff 双标签的独立商品组数量。", priority: "P0" },
    { title: "把 raw_id 从主键降级为线索", detail: "raw_id 多次混入无关商品，不能作为商品组主键；应以款号+商品明细+图片归属+跨组复用共同判定。", priority: "P0" },
    { title: "引入结构差异硬规则", detail: "颜色差异忽略；细肩带/宽肩带、杯型、领口、下扒差异作为人工复核和难例挖掘规则。", priority: "P1" },
    { title: "建立可训练数据准入标签", detail: "训练表必须带 identity_status、coverage_status、clean_roi、instance_overlap、style_group、color_instance_id。", priority: "P1" },
    { title: "ROI 特征只做候选研究", detail: "在组级身份审计通过、ROI 人工复核、coverage audit 通过前，ROI 特征不得进入训练。", priority: "P0" }
  ]
};

function viewSimilarityOptimization(){
  const d = SIM_OPT_DATA;
  const pct = (x) => (Number(x) * 100).toFixed(1) + "%";
  const layerCls = { research:"warn", validation:"mid", frozen:"bad" };
  const layerName = { research:"可研究·不可训练", validation:"规则验证·不进主实验", frozen:"冻结·禁止训练" };
  return `
    <div class="card pad" style="margin:18px">
      <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap">
        <div>
          <h2 style="margin:0 0 6px">相似度优化与训练准入</h2>
          <div class="muted">根据当前审计结论重新整理：身份优先、款号规则、颜色不变、结构差异优先、训练严格冻结。</div>
        </div>
        <span class="pill ${d.mainReadyGroups ? 'ok' : 'bad'}">主实验 ready 商品组：${d.mainReadyGroups}</span>
      </div>

      <div class="grid" style="grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin-top:18px">
        <div class="card"><div class="m">审计组</div><div style="font-size:26px;font-weight:700">${d.funnel.groups}</div></div>
        <div class="card"><div class="m">审计 pair</div><div style="font-size:26px;font-weight:700">${d.funnel.pairs}</div></div>
        <div class="card"><div class="m">映射通过率</div><div style="font-size:26px;font-weight:700">${pct(d.funnel.mappingPairPassRate)}</div></div>
        <div class="card"><div class="m">身份通过率</div><div style="font-size:26px;font-weight:700;color:#c8342b">${pct(d.funnel.identityPassRate)}</div></div>
      </div>

      <h3 style="margin:22px 0 10px">已确认规则</h3>
      <div class="grid" style="grid-template-columns:repeat(2,minmax(0,1fr));gap:10px">
        ${d.rules.map(r => `
          <div class="card" style="padding:12px">
            <div style="display:flex;justify-content:space-between;gap:8px">
              <b>${esc(r.name)}</b>
              <span class="pill ${r.status.includes('瓶颈') || r.status.includes('冻结') ? 'bad' : 'ok'}">${esc(r.status)}</span>
            </div>
            <div class="m" style="margin-top:6px">${esc(r.note)}</div>
          </div>
        `).join("")}
      </div>

      <h3 style="margin:22px 0 10px">训练数据分层</h3>
      ${d.trainingLayers.map(L => `
        <div class="card" style="padding:14px;margin-bottom:10px">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px">
            <b>${esc(layerName[L.level] || L.layer)}</b>
            <span class="pill ${layerCls[L.level] || 'mid'}">${esc(L.layer)}</span>
          </div>
          <div style="margin-top:10px;display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px">
            ${L.items.map(it => `
              <div class="card" style="padding:10px">
                <div><b>${esc(it.name)}</b></div>
                <div class="m" style="margin-top:5px">来源：${esc(it.source)}</div>
                <div class="m" style="margin-top:5px">${esc(it.why)}</div>
                <div style="margin-top:8px"><span class="pill ${L.level === 'frozen' ? 'bad' : L.level === 'research' ? 'warn' : 'ok'}">${esc(it.use)}</span></div>
              </div>
            `).join("")}
          </div>
        </div>
      `).join("")}

      <h3 style="margin:22px 0 10px">优化优先级</h3>
      <div class="card" style="padding:0;overflow:hidden">
        <table style="width:100%;border-collapse:collapse">
          <thead><tr style="background:#f7f8f7"><th style="padding:10px;text-align:left">优先级</th><th style="padding:10px;text-align:left">优化项</th><th style="padding:10px;text-align:left">说明</th></tr></thead>
          <tbody>
            ${d.optimizations.map(o => `
              <tr style="border-top:1px solid #eceeed">
                <td style="padding:10px"><span class="pill ${o.priority === 'P0' ? 'bad' : 'warn'}">${o.priority}</span></td>
                <td style="padding:10px"><b>${esc(o.title)}</b></td>
                <td style="padding:10px" class="m">${esc(o.detail)}</td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      </div>

      <div class="hint" style="margin-top:16px">
        当前结论：可提升相似度的不是“更多训练行”，而是“身份清晰、归属稳定、双标签可信的独立商品组”。在准入前，工作台只展示规则与审计结果，不触发训练。
      </div>
    </div>`;
}
