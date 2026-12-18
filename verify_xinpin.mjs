import { writeFileSync } from "node:fs";
const PORT = 9334;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
const page = list.find((t) => t.type === "page");
const ws = new WebSocket(page.webSocketDebuggerUrl);
let seq = 0; const p = new Map();
ws.onmessage = (e) => { const m = JSON.parse(e.data); if (m.id && p.has(m.id)) { p.get(m.id)(m); p.delete(m.id); } };
await new Promise(r => ws.onopen = r);
const send = (method, params = {}) => { const id = ++seq; ws.send(JSON.stringify({ id, method, params })); return new Promise(r => p.set(id, r)); };
const val = async (e) => (await send("Runtime.evaluate", { expression: e, returnByValue: true, awaitPromise: true })).result.result.value;

await send("Page.enable"); await send("Runtime.enable");
await send("Emulation.setDeviceMetricsOverride", { width: 1280, height: 1000, deviceScaleFactor: 1, mobile: false });
await send("Page.navigate", { url: "http://127.0.0.1:8848/#opp" });
await sleep(1200); await send("Page.reload", { ignoreCache: true }); await sleep(4200);

// 1) 前端文案：来源下拉 + 卡片 pill
console.log("来源下拉:", await val(`JSON.stringify([...(document.querySelector('#oSrc')?.options||[])].map(o=>o.textContent.trim()))`));
console.log("状态下拉:", await val(`JSON.stringify([...(document.querySelector('#oStatus')?.options||[])].map(o=>o.textContent.trim()))`));

// 2) 检查当前批次来源分布（扫描前）
const before = await val(`(async()=>{
  const t=localStorage.getItem('wb_token');
  const d=await (await fetch('/api/opportunities?page=1&page_size=1',{headers:{'Authorization':'Bearer '+t}})).json();
  return JSON.stringify({total:d.total, run:d.run_id, status:d.status_counts});
})()`);
console.log("扫描前:", before);

// 3) 触发扫描
const scan = await val(`(async()=>{
  const t=localStorage.getItem('wb_token');
  const r=await fetch('/api/opportunities/scan',{method:'POST',headers:{'Authorization':'Bearer '+t,'Content-Type':'application/json'},body:'{}'});
  return JSON.stringify({status:r.status, body:(await r.text()).slice(0,300)});
})()`);
console.log("扫描触发:", scan);
ws.close();
