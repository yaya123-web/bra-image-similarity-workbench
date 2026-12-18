import { writeFileSync } from "node:fs";
const PORT = 9334;
const sleep = (ms) => new Promise(r => setTimeout(r, ms));

async function shot(label, width, height, mobile) {
  const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
  const page = list.find(t => t.type === "page");
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  let seq = 0; const pending = new Map();
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
  };
  await new Promise(r => ws.onopen = r);
  const send = (method, params = {}) => {
    const id = ++seq;
    ws.send(JSON.stringify({ id, method, params }));
    return new Promise(r => pending.set(id, r));
  };
  await send("Page.enable");
  await send("Runtime.enable");
  await send("Emulation.setDeviceMetricsOverride",
    { width, height, deviceScaleFactor: 1, mobile });
  await send("Page.navigate", { url: "http://127.0.0.1:8848/#opp" });
  await sleep(1500);
  await send("Page.reload", { ignoreCache: true });
  await sleep(8000);
  const r = await send("Page.captureScreenshot", { format: "png", captureBeyondViewport: true });
  writeFileSync(`shots/${label}.png`, Buffer.from(r.result.data, "base64"));
  const m = await send("Runtime.evaluate", {
    expression: "JSON.stringify({sw:document.documentElement.scrollWidth,vw:document.documentElement.clientWidth})",
    returnByValue: true,
  });
  console.log(label, m.result.result.value);
  ws.close();
}

await shot("final_mobile", 414, 980, true);
await shot("final_desktop", 1280, 1500, false);
