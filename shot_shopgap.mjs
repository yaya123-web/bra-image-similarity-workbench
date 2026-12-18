import { writeFileSync } from "node:fs";
const PORT = 9334;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
const page = list.find((t) => t.type === "page");
const ws = new WebSocket(page.webSocketDebuggerUrl);
let seq = 0;
const pending = new Map();
const errors = [];
ws.onmessage = (ev) => {
  const m = JSON.parse(ev.data);
  if (m.method === "Runtime.exceptionThrown") {
    errors.push("EXC " + (m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text));
  }
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
};
await new Promise((r) => (ws.onopen = r));
const send = (method, params = {}) => {
  const id = ++seq;
  ws.send(JSON.stringify({ id, method, params }));
  return new Promise((r) => pending.set(id, r));
};
const click = (sel) => send("Runtime.evaluate", {
  expression: `(() => { const b = document.querySelector(${JSON.stringify(sel)}); if(!b) return 'missing ${sel}'; b.click(); return 'ok'; })()`,
  returnByValue: true,
});

await send("Page.enable");
await send("Runtime.enable");
await send("Emulation.setDeviceMetricsOverride", { width: 1280, height: 1200, deviceScaleFactor: 1, mobile: false });
await send("Page.navigate", { url: "http://127.0.0.1:8848/#opp" });
await sleep(1200);
await send("Page.reload", { ignoreCache: true });
await sleep(4000);

console.log("点按店铺:", (await click('#oView button[data-v="shop"]')).result.result.value);
await sleep(3500);
const r = await send("Page.captureScreenshot", { format: "png" });
writeFileSync("shots/shopgap2.png", Buffer.from(r.result.data, "base64"));

const m = await send("Runtime.evaluate", {
  expression: `JSON.stringify({cards: document.querySelectorAll('.opp').length,
    first: (document.querySelector('.opp .t-title')||{}).textContent,
    sub: (document.querySelector('.opp .t-sub')||{}).innerText,
    strips: document.querySelectorAll('.more-strip').length})`,
  returnByValue: true,
});
console.log("渲染:", m.result.result.value);
console.log("JS 异常:", errors.length ? errors.slice(0, 3) : "无");
ws.close();
