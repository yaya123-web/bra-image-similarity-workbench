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
  if (m.method === "Runtime.exceptionThrown") errs.push(m.params.exceptionDetails.text + " " + (m.params.exceptionDetails.exception?.description || ""));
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
await send("Emulation.setDeviceMetricsOverride", { width: 1280, height: 1150, deviceScaleFactor: 1, mobile: false });
await send("Page.navigate", { url: "http://127.0.0.1:8848/#opp" });
await sleep(1200);
await send("Page.reload", { ignoreCache: true });
await sleep(4500);

await ev(`document.querySelector('#oView button[data-v="calib"]').click()`);
await sleep(3500);
const r1 = await ev(`(() => { const b = document.querySelector('#calHist'); if(!b) return 'no-btn'; b.click(); return 'ok'; })()`);
console.log("打开已判记录:", r1.result.result.value);
await sleep(3000);

const info = await ev(`JSON.stringify({
  h3: (document.querySelector('.sheet h3')||{}).textContent,
  rows: document.querySelectorAll('.sheet .ch-row').length,
  first: (document.querySelector('.sheet .ch-row')||{}).innerText?.slice(0,120)
})`);
console.log(info.result.result.value);
const s = await send("Page.captureScreenshot", { format: "png" });
writeFileSync("shots/calib_hist.png", Buffer.from(s.result.data, "base64"));
console.log("JS 异常:", errs.length ? errs.slice(0, 2) : "无");
ws.close();
