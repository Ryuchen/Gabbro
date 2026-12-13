#pragma once
#include "http.h"

// Everything is served from the loopback origin. No CDN or credentials.
inline void console_page(Http& client){
    const string page=R"site(<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>本机推理 · oMLX</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#142e32;background:#f3f5f3;font:15px/1.6 system-ui,sans-serif}
main{width:min(980px,92%);margin:38px auto}header,.row{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header{justify-content:space-between;margin-bottom:32px}h1{font-size:30px;letter-spacing:-1px;margin:5px 0}
h2{font-size:17px;margin:0 0 16px}small,label{color:#53696a}code{color:#486164}
.tag{color:#12634e;background:#d6f1e4;padding:5px 12px;border-radius:20px;font-size:13px}
section{background:white;border:1px solid #dce5e0;border-radius:16px;padding:24px;margin:16px 0}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:18px;margin-top:24px}
strong{font-variant-numeric:tabular-nums;font-size:24px;display:block;font-weight:550}
button,select,textarea,input{font:inherit;color:inherit}button,select{border:1px solid #c9d6d1;background:white;padding:8px 14px;border-radius:9px;cursor:pointer}
button:hover{background:#edf5f2}button:disabled{opacity:.55;cursor:progress}button.primary{background:#135d53;border-color:#135d53;color:white}
select{max-width:100%;flex:1}textarea{padding:14px;border:1px solid #c9d6d1;border-radius:10px;width:100%;resize:vertical;min-height:110px;margin-bottom:12px}
#reply{white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.75}#reply:not(:empty){border-top:1px solid #dce5e0;padding:16px 0 4px;margin-top:22px}
#message{color:#873527}#metrics{display:block;color:#53696a}input[type=file]{font-size:13px;max-width:100%}
@media(max-width:640px){.stats{grid-template-columns:repeat(2,1fr)}section{padding:16px}main{margin:20px auto}}
</style></head>
<body><main><header><div><small>oMLX　/　C++ · MLX · Metal</small><h1>本机推理</h1><code id="address"></code></div><span class="tag" id="status">正在连接</span></header>
<section><h2>模型管理</h2><div class="row"><select aria-label="模型" id="model"></select>
<button id="load">加载</button><button id="unload">卸载</button><button id="clear">清除缓存</button></div>
<div class="stats"><div><small>MLX 活跃内存</small><strong id="memory">—</strong></div><div><small>已完成生成请求</small><strong id="requests">—</strong></div>
<div><small>生成 token</small><strong id="tokens">—</strong></div><div><small>缓存前缀 token</small><strong id="cache">—</strong></div></div></section>
<section><h2>测试推理</h2><form id="form"><textarea required id="prompt" aria-label="输入消息" placeholder="输入问题，也可以附上一张图片"></textarea>
<div class="row"><button class="primary" type="submit">发送</button><input id="image" type="file" accept="image/png,image/jpeg,image/webp"><label><input id="thinking" type="checkbox"> 开启思考</label></div></form>
<div id="reply" aria-live="polite"></div><small id="metrics"></small></section>
<div id="message" role="alert"></div><small>仅本机访问。每次测试独立生成，单次最多输出 512 个 token。</small></main>
<script>
const el=id=>document.getElementById(id)
el('address').textContent=location.origin+'/v1'
async function api(path,method='GET',body){
 const res=await fetch(path,{method,headers:{'Content-Type':'application/json'},body:body?JSON.stringify(body):undefined})
 const j=await res.json()
 if(!res.ok)throw Error(j.error?.message||res.status)
 return j
}
async function refresh(){
 const s=await api('/api/status')
 el('memory').textContent=(s.mlx_bytes/1073741824).toFixed(2)+' GiB'
 el('requests').textContent=s.requests
 el('tokens').textContent=s.generated_tokens
 el('cache').textContent=s.cached_tokens
 el('status').textContent=s.ready?'已加载 · '+s.active_model:'模型已卸载'
 if(!el('model').options.length)for(const m of (await api('/v1/models')).data)el('model').add(new Option(m.id,m.id,m.loaded,m.loaded))
}
async function run(fn){
 for(const b of document.querySelectorAll('button,select'))b.disabled=true
 el('message').textContent=''
 try{await fn();await refresh()}catch(e){el('message').textContent=e.message}
 finally{for(const b of document.querySelectorAll('button,select'))b.disabled=false}
}
for(const op of ['load','unload'])el(op).onclick=()=>run(()=>api('/v1/models/'+encodeURIComponent(el('model').value)+'/'+op,'POST',{}))
el('clear').onclick=()=>run(()=>api('/api/cache','DELETE'))
el('form').onsubmit=e=>{
 e.preventDefault()
 run(async()=>{
  el('reply').textContent='生成中…'
  el('metrics').textContent=''
  const file=el('image').files[0],parts=[]
  if(file){
   if(file.size>8*1024*1024)throw Error('图片不能超过 8 MiB')
   const url=await new Promise((ok,fail)=>{const reader=new FileReader();reader.onload=()=>ok(reader.result);reader.onerror=fail;reader.readAsDataURL(file)})
   parts.push({type:'image_url',image_url:{url}})
  }
  parts.push({type:'text',text:el('prompt').value})
  const j=await api('/v1/chat/completions','POST',{model:el('model').value,messages:[{role:'user',content:parts}],max_tokens:512,enable_thinking:el('thinking').checked})
  el('reply').textContent=j.choices[0].message.content
  el('metrics').textContent='模型首 token '+(j.metrics.ttft_s*1000).toFixed(0)+' ms　生成 '+j.metrics.decode_tps.toFixed(1)+' tok/s　命中缓存 '+j.metrics.cached_tokens+' token'
 })
}
run(async()=>{})
</script></body></html>)site";
    client.started=true;
    client.send_all("HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\n"
        "Cache-Control: no-store\r\nX-Frame-Options: DENY\r\n"
        "Content-Security-Policy: default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors 'none'\r\n"
        "Connection: close\r\nContent-Length: "+to_string(page.size())+"\r\n\r\n"+page);
}
