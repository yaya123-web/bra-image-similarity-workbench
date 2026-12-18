import { writeFileSync } from "node:fs";
const list = await (await fetch('http://127.0.0.1:9334/json/list')).json();
const page = list.find(t=>t.type==='page');
const ws = new WebSocket(page.webSocketDebuggerUrl);
let seq=0; const p=new Map(); const errs=[];
ws.onmessage=e=>{const m=JSON.parse(e.data); if(m.method==='Runtime.exceptionThrown')errs.push(m.params.exceptionDetails.text); if(m.id&&p.has(m.id)){p.get(m.id)(m);p.delete(m.id);}};
await new Promise(r=>ws.onopen=r);
const send=(method,params={})=>{const id=++seq;ws.send(JSON.stringify({id,method,params}));return new Promise(r=>p.set(id,r));};
const val=async e=>(await send('Runtime.evaluate',{expression:e,returnByValue:true,awaitPromise:true})).result.result.value;
const sleep=ms=>new Promise(r=>setTimeout(r,ms));

await send('Page.enable'); await send('Runtime.enable');
await send('Emulation.setDeviceMetricsOverride',{width:1360,height:1000,deviceScaleFactor:1,mobile:false});
await send('Page.navigate',{url:'http://127.0.0.1:8848/#opp'});
await sleep(1200); await send('Page.reload',{ignoreCache:true}); await sleep(4200);

// 1) 对标看板：确认没有 shop/calib 视图切换，只有机会点
console.log('对标看板:', await val(`JSON.stringify({
  tabs:[...document.querySelectorAll('#tabs .tab')].map(x=>x.textContent.trim().replace(/\\s+/g,'')),
  hasOView:!!document.querySelector('#oView'),
  hasOType:!!document.querySelector('#oType'),
  cards:document.querySelectorAll('.opp').length,
  newTierPills:[...document.querySelectorAll('.t-sub .pill')].filter(x=>x.textContent.includes('新品')).map(x=>x.textContent.trim()).slice(0,3)
})`));
let s=await send('Page.captureScreenshot',{format:'png'});
writeFileSync('shots/refactor_opp.png',Buffer.from(s.result.data,'base64'));

// 2) 差异池
await val(`document.querySelector('#tabs .tab[data-view="diff"]').click()`);
await sleep(3000);
console.log('差异池:', await val(`JSON.stringify({
  error:document.body.innerText.includes('数据库连接失败'),
  total:(document.body.innerText.match(/共\\s*([\\d,]+)\\s*个新上榜款/)||[])[1]||'?',
  cards:document.querySelectorAll('.pcard').length,
  first:[...document.querySelectorAll('.pcard .meta')].slice(0,2).map(x=>x.innerText.replace(/\\n/g,' | ')),
  hasDateFilter:!!document.querySelector('#dDate'),
  hasStatusFilter:!!document.querySelector('#dStatus')
})`));
s=await send('Page.captureScreenshot',{format:'png'});
writeFileSync('shots/refactor_diff.png',Buffer.from(s.result.data,'base64'));

// 3) 工具区
await val(`document.querySelector('#tabs .tab[data-view="tools"]').click()`);
await sleep(3000);
console.log('工具区:', await val(`JSON.stringify({
  error:document.body.innerText.includes('数据库连接失败'),
  subs:[...document.querySelectorAll('[data-ts]')].map(x=>x.textContent.trim()),
  hasShopContent:document.body.innerText.includes('缺口')||document.body.innerText.includes('完全空白')
})`));
s=await send('Page.captureScreenshot',{format:'png'});
writeFileSync('shots/refactor_tools.png',Buffer.from(s.result.data,'base64'));

console.log('JS异常:',errs.length?errs.slice(0,3):'无');
ws.close();
