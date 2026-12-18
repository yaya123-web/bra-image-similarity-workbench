import { writeFileSync } from "node:fs";
const PORT = 9334;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
const page = list.find((t) => t.type === "page");
const ws = new WebSocket(page.webSocketDebuggerUrl);
let seq = 0;
const pending = new Map();
const errs = [];
ws.onmessage = (ev) => {
  const m = JSON.parse(ev.data);
  if (m.method === "Runtime.exceptionThrown") errs.push(m.params.exceptionDetails.text + " " + (m.params.exceptionDetails.exception?.description||""));
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
};
await new Promise((r) => (ws.onopen = r));
const send = (method, params = {}) => {
  const id = ++seq;
  ws.send(JSON.stringify({ id, method, params }));
  return new Promise((r) => pending.set(id, r));
};
const ev = (e) => send("Runtime.evaluate", { expression: e, returnByValue: true });

await send("Page.enable");
await send("Runtime.enable");
await send("Emulation.setDeviceMetricsOverride", { width: 1280, height: 1200, deviceScaleFactor: 1, mobile: false });
await send("Page.navigate", { url: "http://127.0.0.1:8848/#opp" });
await sleep(1200);
await send("Page.reload", { ignoreCache: true });
await sleep(4200);

const r1 = await ev(`(() => {
  const b = document.querySelector('#oView button[data-v="calib"]');
  if (!b) return 'no-btn';
  b.click(); return 'clicked';
})()`);
console.log("切校准:", r1.result.result.value);
await sleep(4000);

const info = await ev(`JSON.stringify({
  pairs: document.querySelectorAll('.calib-pair').length,
  head: (document.querySelector('.card .t-title')||{}).textContent,
  sub: (document.querySelector('.card .t-sub')||{}).innerText,
  firstScore: (document.querySelector('.calib-pair .sc')||{}).textContent
})`);
console.log(info.result.result.value);

const s = await send("Page.captureScreenshot", { format: "png" });
writeFileSync("shots/calib_view.png", Buffer.from(s.result.data, "base64"));

// 点第一个「同款」看是否记上
const r2 = await ev(`(() => {
  const b = document.querySelector('[data-cv="same"]');
  if (!b) return 'no-btn'; b.click(); return b.dataset.pk;
})()`);
console.log("点同款:", String(r2.result.result.value).slice(0, 60));
await sleep(2500);
const info2 = await ev(`JSON.stringify({
  pairs: document.querySelectorAll('.calib-pair').length,
  sub: (document.querySelector('.card .t-sub')||{}).innerText
})`);
console.log("判后:", info2.result.result.value);
console.log("JS 异常:", errs.length ? errs.slice(0,2) : "无");
ws.close();
