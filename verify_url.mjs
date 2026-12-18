import { writeFileSync } from "node:fs";
const PORT = 9334;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
const page = list.find((t) => t.type === "page");
const ws = new WebSocket(page.webSocketDebuggerUrl);
let seq = 0; const p = new Map(); const errs = [];
ws.onmessage = (e) => { const m = JSON.parse(e.data);
  if (m.method === "Runtime.exceptionThrown") errs.push(m.params.exceptionDetails.text);
  if (m.id && p.has(m.id)) { p.get(m.id)(m); p.delete(m.id); } };
await new Promise(r => ws.onopen = r);
const send = (method, params = {}) => { const id = ++seq; ws.send(JSON.stringify({ id, method, params })); return new Promise(r => p.set(id, r)); };
const val = async (e) => (await send("Runtime.evaluate", { expression: e, returnByValue: true, awaitPromise: true })).result.result.value;

await send("Page.enable"); await send("Runtime.enable");
await send("Page.navigate", { url: "http://127.0.0.1:8848/#opp" });
await sleep(1200); await send("Page.reload", { ignoreCache: true }); await sleep(4500);

// 从页面已加载的数据里找一条含中文 query 的聚水潭图 URL
const r = await val(`(() => {
  const imgs = [...document.querySelectorAll('.opp img')].map(i=>i.getAttribute('src')||'').filter(s=>s.includes('images-erp.sursung.com'));
  const sample = imgs[0] || '';
  const hasRawChinese = /[\\u4e00-\\u9fa5]/.test(sample);
  // 检查所有已加载图片的 naturalWidth，统计加载失败数
  const jstImgs = [...document.querySelectorAll('.opp img')].filter(i=>(i.getAttribute('src')||'').includes('images-erp.sursung.com'));
  const broken = jstImgs.filter(i=>i.complete && i.naturalWidth===0).length;
  return JSON.stringify({sample:sample.slice(0,180), hasRawChinese, jstCount:jstImgs.length, broken});
})()`);
console.log(r);
console.log("JS 异常:", errs.length ? errs.slice(0,3) : "无");
ws.close();
