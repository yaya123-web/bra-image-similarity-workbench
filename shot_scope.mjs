import { writeFileSync } from "node:fs";
const PORT = 9334;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
const page = list.find((t) => t.type === "page");
const ws = new WebSocket(page.webSocketDebuggerUrl);
let seq = 0;
const pending = new Map();
ws.onmessage = (ev) => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
};
await new Promise((r) => (ws.onopen = r));
const send = (method, params = {}) => {
  const id = ++seq;
  ws.send(JSON.stringify({ id, method, params }));
  return new Promise((r) => pending.set(id, r));
};
const ev = (expr) => send("Runtime.evaluate", { expression: expr, returnByValue: true });

await send("Page.enable");
await send("Runtime.enable");
await send("Emulation.setDeviceMetricsOverride", { width: 1280, height: 900, deviceScaleFactor: 1, mobile: false });
await send("Page.navigate", { url: "http://127.0.0.1:8848/#opp" });
await sleep(1200);
await send("Page.reload", { ignoreCache: true });
await sleep(4500);

// 打开「我店范围」弹层
const r1 = await ev(`(() => { const b = document.querySelector('#oScope'); if(!b) return 'no-btn'; b.click(); return b.textContent.trim(); })()`);
console.log("范围按钮:", r1.result.result.value);
await sleep(900);

const s1 = await send("Page.captureScreenshot", { format: "png" });
writeFileSync("shots/own_scope.png", Buffer.from(s1.result.data, "base64"));

const r2 = await ev(`(() => {
  const rows = [...document.querySelectorAll('[data-scope]')];
  return JSON.stringify({n: rows.length,
    checked: rows.filter(x=>x.checked).map(x=>x.dataset.scope),
    head: (document.querySelector('.sheet h3')||{}).textContent});
})()`);
console.log("弹层:", r2.result.result.value);
ws.close();
