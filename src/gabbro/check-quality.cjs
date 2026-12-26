#!/usr/bin/env node
// Compare two request configurations against a running server on fixed prompts.
// Reports token agreement, first divergence, renormalized shared-top-k KL of the
// per-position logprob distributions, selected-token logprob drift, and wall time.
// Exits non-zero when outputs differ unless --allow-diff.
// Usage: node src/gabbro/check-quality.cjs [--port P] [--model ID] [--a JSON] [--b JSON]
//        [--max-tokens N] [--top-logprobs K] [--allow-diff] [--prompts file:offset:length,...]
const fs=require("node:fs")
const assert=require("node:assert/strict")

function arg(name,fallback){
  const i=process.argv.indexOf("--"+name)
  return i>=0&&i+1<process.argv.length?process.argv[i+1]:fallback
}
const port=arg("port","18092"),modelArg=arg("model",null)
const maxTokens=Number(arg("max-tokens","64")),topK=Number(arg("top-logprobs","5"))
const allowDiff=process.argv.includes("--allow-diff")
const cfgA=JSON.parse(arg("a","{}")),cfgB=JSON.parse(arg("b","{}"))
const promptSpecs=arg("prompts","data/bench_corpora/novel_en.txt:0:2875,data/bench_corpora/code_python.txt:0:3730").split(",")
const address="http://127.0.0.1:"+port

// A byte slice may end mid UTF-8 character; step forward to the next lead byte.
function sliceUtf8(file,offset,length){
  const buf=fs.readFileSync(file)
  let end=Math.min(buf.length,offset+length)
  while(end<buf.length&&(buf[end]&0xC0)===0x80)end++
  return buf.subarray(offset,end).toString("utf8")
}

async function post(path,body){
  const r=await fetch(address+path,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)})
  const doc=await r.json()
  if(!r.ok||doc.error)throw new Error((doc.error&&doc.error.message)||("HTTP "+r.status))
  return doc
}

function baseRequest(model,prompt){
  return {model,messages:[{role:"user",content:prompt}],temperature:0,seed:1234,
    max_tokens:maxTokens,stream:false,cache_prompt:false,return_token_ids:true,
    logprobs:true,top_logprobs:topK,chat_template_kwargs:{enable_thinking:false}}
}

// KL(A||B) renormalized over the support both positions list, plus overlap and drift.
function sharedStats(a,b){
  const ka=new Map(),kb=new Map()
  const put=(m,e)=>m.set(e.bytes.join(","),e.logprob)
  put(ka,a);for(const e of a.top_logprobs||[])put(ka,e)
  put(kb,b);for(const e of b.top_logprobs||[])put(kb,e)
  let shared=0,za=0,zb=0
  for(const [key,la] of ka)if(kb.has(key)){shared++;za+=Math.exp(la);zb+=Math.exp(kb.get(key))}
  let kl=Number.NaN
  if(za>0&&zb>0){
    kl=0
    for(const [key,la] of ka){
      if(!kb.has(key))continue
      const p=Math.exp(la)/za,q=Math.exp(kb.get(key))/zb
      kl+=p*(Math.log(p)-Math.log(q))
    }
  }
  return {kl,shared,sizeA:ka.size,dlog:Math.abs(a.logprob-b.logprob)}
}

async function main(){
  const health=await fetch(address+"/health").then(r=>r.json()).catch(()=>null)
  assert.ok(health&&health.status==="healthy","server not healthy on port "+port)
  const model=modelArg||health.default_model
  assert.ok(model,"pass --model or use a server with a default model")
  const prompts=promptSpecs.map(spec=>{
    const parts=spec.trim().split(":")
    assert.equal(parts.length,3,"prompt spec must be file:offset:length, got "+spec)
    return sliceUtf8(parts[0],Number(parts[1]),Number(parts[2]))
  })

  console.log("model "+model+"  max_tokens "+maxTokens+"  top_logprobs "+topK)
  console.log("wall times are informational: they include any server-side model reload after idle and the logprob reporting path")
  let identicalCount=0,worstKl=0,klSum=0,klN=0,worstDrift=0,mismatches=0
  for(let i=0;i<prompts.length;i++){
    const t0=Date.now()
    const ra=await post("/v1/chat/completions",{...baseRequest(model,prompts[i]),...cfgA})
    const msA=Date.now()-t0
    const t1=Date.now()
    const rb=await post("/v1/chat/completions",{...baseRequest(model,prompts[i]),...cfgB})
    const msB=Date.now()-t1
    const choice=ra.choices[0]
    const idsA=ra.token_ids||[],idsB=rb.token_ids||[]
    const lpA=(choice.logprobs&&choice.logprobs.content)||[]
    const lpB=(rb.choices[0].logprobs&&rb.choices[0].logprobs.content)||[]
    if(idsA.length!==lpA.length||idsB.length!==lpB.length)
      console.log("  note: logprob entries ("+lpA.length+"/"+lpB.length+") differ from token_ids ("+idsA.length+"/"+idsB.length+"); distributions compared on the common prefix only")
    let firstDiff=-1
    const n=Math.min(idsA.length,idsB.length)
    for(let j=0;j<n;j++)if(idsA[j]!==idsB[j]){firstDiff=j;break}
    const identical=firstDiff<0&&idsA.length===idsB.length
    if(identical)identicalCount++;else mismatches++
    // Distribution comparison stops at the first divergence; later positions are unrelated texts.
    const limit=firstDiff<0?n:firstDiff
    let klSumP=0,klNP=0,ovSum=0,driftMax=0
    for(let j=0;j<limit&&j<lpA.length&&j<lpB.length;j++){
      const s=sharedStats(lpA[j],lpB[j])
      if(Number.isFinite(s.kl)){klSumP+=s.kl;klNP++;worstKl=Math.max(worstKl,s.kl)}
      ovSum+=s.shared/Math.max(1,s.sizeA)
      driftMax=Math.max(driftMax,s.dlog)
    }
    if(klNP){klSum+=klSumP/klNP;klN++;worstDrift=Math.max(worstDrift,driftMax)}
    console.log("prompt "+(i+1)+" ("+prompts[i].length+" chars): A "+idsA.length+" tokens/"+msA+"ms  B "+idsB.length+" tokens/"+msB+"ms")
    console.log("  "+(identical?"identical":"DIFFER at token "+firstDiff+", prefix agreement "+(n?(100*firstDiff/n).toFixed(1):"100.0")+"%")+
      "  mean_kl_shared_topk="+(klNP?(klSumP/klNP).toFixed(4):"n/a")+
      "  topk_overlap="+(limit?(ovSum/limit).toFixed(3):"n/a")+
      "  max_selected_dlogprob="+(klNP?driftMax.toFixed(4):"n/a"))
  }
  console.log("summary: "+identicalCount+"/"+prompts.length+" prompts identical; worst KL "+(klN?worstKl.toFixed(4):"n/a")+
    "; mean per-prompt KL "+(klN?(klSum/klN).toFixed(4):"n/a")+"; worst selected-token logprob drift "+(klN?worstDrift.toFixed(4):"n/a"))
  if(mismatches&&!allowDiff){console.log("FAIL: outputs differ between configurations");process.exit(1)}
  if(mismatches)console.log("note: --allow-diff given; differences are reported only")
}
main().catch(e=>{console.error("check-quality: "+e.message);process.exit(2)})