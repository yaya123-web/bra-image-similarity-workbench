import { writeFileSync } from "node:fs";
const PORT = 9334;
const sleep = (ms) => new Promise(r => setTimeout(r, ms));

async function main() {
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
  const args = process.argv.slice(2);
  const label = args[0] || "shot";
  const width = Number(args[1] || 1280);
  const height = Number(args[2] || 1300);
  const hash = args[3] || "#opp";
  const mobile = args[4] === "1";

  await send("Page.enable");
  await send("Runtime.enable");
  await send("Emulation.setDeviceMetricsOverride", {
    width, height, deviceScaleFactor: 1, mobile,
  });
  await send("Page.navigate", { url: "http://127.0.0.1:8848/" + hash });
  await sleep(1200);
  await send("Page.reload", { ignoreCache: true });
  await sleep(3200);
  await send("Runtime.evaluate", { expression: "window.scrollTo(0,0)" });
  await sleep(900);
  const r = await send("Page.captureScreenshot", { format: "png" });
  writeFileSync(`shots/${label}.png`, Buffer.from(r.result.data, "base64"));
  const m = await send("Runtime.evaluate", {
    expression: "JSON.stringify({sw:document.documentElement.scrollWidth,vw:document.documentElement.clientWidth,sh:document.documentElement.scrollHeight})",
    returnByValue: true,
  });
  console.log(label, m.result.result.value);
  ws.close();
}
main().catch((e) => console.log("错误:", e.message));
