import { writeFileSync } from "node:fs";
const PORT = 9333;
const sleep = (ms) => new Promise(r => setTimeout(r, ms));
const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
const page = list.find(t => t.type === "page");
const ws = new WebSocket(page.webSocketDebuggerUrl);
let seq = 0; const pending = new Map();
ws.onmessage = (ev) => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } };
await new Promise(r => ws.onopen = r);
const send = (method, params = {}) => { const id = ++seq; ws.send(JSON.stringify({ id, method, params })); return new Promise(r => pending.set(id, r)); };

await send("Page.enable");
await send("Runtime.enable");
await send("Page.navigate", { url: "http://127.0.0.1:8848/#opp" });
await sleep(1200);
await send("Page.reload", { ignoreCache: true });   // hash 相同不会重载文档，必须显式刷
await sleep(7000);

const box = await send("Runtime.evaluate", {
  expression: `(() => {
    const i = [...document.querySelectorAll("img")]
      .filter(x => x.src && !x.src.startsWith("data:") && x.naturalWidth >= 80)[0];
    const r = i.getBoundingClientRect();
    return JSON.stringify({ x: r.x + r.width / 2, y: r.y + r.height / 2 });
  })()`,
  returnByValue: true,
});
const pt = JSON.parse(box.result.result.value);
await send("Input.dispatchMouseEvent", { type: "mouseMoved", x: pt.x, y: pt.y });
await send("Input.dispatchMouseEvent", { type: "mousePressed", x: pt.x, y: pt.y, button: "left", clickCount: 1 });
await send("Input.dispatchMouseEvent", { type: "mouseReleased", x: pt.x, y: pt.y, button: "left", clickCount: 1 });
await sleep(800);

const res = await send("Runtime.evaluate", {
  expression: `JSON.stringify({
    open: document.getElementById("lb").classList.contains("on"),
    cap: document.querySelector("#lb .cap").textContent.slice(0, 50),
    srcHead: document.querySelector("#lb img").src.slice(0, 70),
    overflow: document.body.style.overflow
  })`,
  returnByValue: true,
});
console.log("放大结果:", res.result.result.value);

const shot = await send("Page.captureScreenshot", { format: "png" });
writeFileSync("shots/lb_ok.png", Buffer.from(shot.result.data, "base64"));
console.log("截图 shots/lb_ok.png");

// 再测 Esc 关闭
await send("Input.dispatchKeyEvent", { type: "keyDown", key: "Escape", code: "Escape", windowsVirtualKeyCode: 27 });
await sleep(400);
const closed = await send("Runtime.evaluate", {
  expression: `JSON.stringify({ open: document.getElementById("lb").classList.contains("on"), overflow: document.body.style.overflow })`,
  returnByValue: true,
});
console.log("Esc 关闭:", closed.result.result.value);
ws.close();
