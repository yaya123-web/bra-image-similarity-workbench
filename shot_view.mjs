import { writeFileSync } from "node:fs";
const PORT = 9334;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
const page = list.find((t) => t.type === "page");
if (!page) { console.log("没有可用页面"); process.exit(1); }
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

const args = process.argv.slice(2);
const hash = args[0] || "#opp";
const label = args[1] || "shot";
const width = Number(args[2] || 1280);
const height = Number(args[3] || 1300);

await send("Page.enable");
await send("Runtime.enable");
await send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: width < 760 });
await send("Page.navigate", { url: "http://127.0.0.1:8848/" + hash });
await sleep(1200);
await send("Page.reload", { ignoreCache: true });
await sleep(3800);

const r = await send("Page.captureScreenshot", { format: "png" });
writeFileSync(`shots/${label}.png`, Buffer.from(r.result.data, "base64"));
const m = await send("Runtime.evaluate", {
  expression: "JSON.stringify({sw:document.documentElement.scrollWidth,vw:document.documentElement.clientWidth,txt:(document.body.innerText||'').slice(0,200)})",
  returnByValue: true,
});
console.log(label, m.result.result.value.slice(0, 300));
ws.close();
