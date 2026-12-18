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
await send("Emulation.setDeviceMetricsOverride", { width: 1280, height: 1000, deviceScaleFactor: 1, mobile: false });
await send("Page.navigate", { url: "http://127.0.0.1:8848/#comp" });
await sleep(1200); await send("Page.reload", { ignoreCache: true }); await sleep(4000);

// 切到「竞店新品」来源（用户报错的场景）
const r = await val(`(async()=>{
  const s=document.querySelector('#cSrc');
  if(!s) return 'no-select';
  s.value='search'; s.dispatchEvent(new Event('change'));
  await new Promise(r=>setTimeout(r,2000));
  return JSON.stringify({
    src:s.value,
    hasError:document.body.innerText.includes('数据库连接失败')||document.body.innerText.includes('DB_UNAVAILABLE'),
    cards:document.querySelectorAll('.comp-card, .comp-item, [class*=comp]').length,
    bodyHead:document.body.innerText.slice(0,300)
  });
})()`);
console.log("竞店新品页:", r);

const s = await send("Page.captureScreenshot", { format: "png" });
writeFileSync("shots/verify_comp_fix.png", Buffer.from(s.result.data, "base64"));
console.log("JS 异常:", errs.length ? errs.slice(0,3) : "无");
ws.close();
