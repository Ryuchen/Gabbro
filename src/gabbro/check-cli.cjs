#!/usr/bin/env node
// Run from the repository. All subprocesses get an isolated HOME and config.
const assert=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path")
const {spawn,spawnSync,execFile}=require("node:child_process")
const {promisify}=require("node:util"),run=promisify(execFile)
const net=require("node:net"),http=require("node:http")
const root=path.resolve(".dev/cpp"),bin=root+"/gabbro",tmp=fs.mkdtempSync(root+"/cli-check-")
const home=tmp+"/home",base=tmp+"/config",mock=tmp+"/bin",models=tmp+"/models"
const env={HOME:home,CFFIXED_USER_HOME:home,GABBRO_BASE_PATH:base,TMPDIR:tmp,PATH:mock+":/usr/bin:/bin",NO_PROXY:"*",LC_ALL:"C"}
const mkdir=p=>fs.mkdirSync(p,{recursive:true})
const write=(file,s)=>{mkdir(path.dirname(file));fs.writeFileSync(file,s,{mode:0o700})}
const read=p=>fs.readFileSync(p,"utf8"),json=p=>JSON.parse(read(p))
for(const dir of [base,home,mock])mkdir(dir)
function invoke(args,code=0,exe=bin){
  const r=spawnSync(exe,args,{env,timeout:15000,encoding:"utf8"})
  assert.equal(r.status,code,args.join(" ")+" "+r.stdout+" "+r.stderr)
  return r.stdout
}
async function bind(server,host="127.0.0.1"){
  await new Promise((ok,no)=>server.once("error",no).listen(0,host,ok))
  return server.address().port
}
async function freePort(){
  const s=net.createServer(),port=await bind(s)
  await new Promise(ok=>s.close(ok))
  return port
}
let active
async function serve(args,port,overrides={}){
  const child=spawn(bin,["serve","--port",String(port),...args],{env:{...env,...overrides},stdio:["ignore","pipe","pipe"]})
  active=child
  let log=""
  await new Promise((ok,no)=>{
    const deadline=setTimeout(()=>no(Error("No server ready event "+log)),15000)
    child.on("error",no)
    child.on("exit",()=>{clearTimeout(deadline);no(Error("Server exited "+log))})
    child.stderr.on("data",b=>log+=b)
    child.stdout.on("data",b=>{
      log+=b
      if(log.includes("Server ready on port "+port)){clearTimeout(deadline);ok()}
    })
  })
  const response=await fetch("http://127.0.0.1:"+port+"/health")
  assert.equal((await response.json()).status,"healthy")
}
async function stop(){
  if(!active)return
  if(active.exitCode===null&&active.signalCode===null){
    const done=new Promise(ok=>active.once("exit",ok))
    active.kill("SIGTERM");await done
  }
  active=null
}
async function check(){
  const fixtureDir=tmp+"/model with spaces"
  const preflight=dir=>spawnSync(path.join(__dirname,"check-model"),[dir],{env,encoding:"utf8"})
  const missing=preflight(fixtureDir)
  assert.equal(missing.status,1)
  assert.match(missing.stderr,/config\.json/)
  write(fixtureDir+"/config.json","{}")
  write(fixtureDir+"/model-00001-of-00001.safetensors","")
  const empty=preflight(fixtureDir)
  assert.equal(empty.status,1)
  assert.match(empty.stderr,/No nonempty model weights/)
  write(fixtureDir+"/model-00001-of-00001.safetensors","fixture")
  assert.equal(preflight(fixtureDir).status,0)
  console.log("PASS model preflight for missing config, empty weights and shard paths with spaces")

  const groups={
    "serve": [
      "--model-dir",
      "--host",
      "--port",
      "--log-level",
      "--sse-keepalive-mode",
      "--max-audio-upload-size",
      "--max-image-upload-size",
      "--max-image-side-length",
      "--max-concurrent-requests",
      "--embedding-batch-size",
      "--memory-guard",
      "--memory-guard-gb",
      "--paged-ssd-cache-dir",
      "--paged-ssd-cache-max-size",
      "--hot-cache-max-size",
      "--hot-cache-write-through",
      "--no-cache",
      "--initial-cache-blocks",
      "--mcp-config",
      "--hf-endpoint",
      "--hf-cache",
      "--no-hf-cache",
      "--ms-endpoint",
      "--http-proxy",
      "--https-proxy",
      "--no-proxy",
      "--ca-bundle",
      "--tls-port",
      "--tls-cert",
      "--tls-key",
      "--base-path",
      "--api-key",
      "--headless"
    ],
    "launch": [
      "--model",
      "--host",
      "--port",
      "--api-key",
      "--tools-profile",
      "--opus",
      "--sonnet",
      "--haiku",
      "--cross-session"
    ]
  }
  let count=0
  for(const [cmd,flags] of Object.entries(groups)){
    const help=invoke([...cmd.split(" "),"--help"])
    const actual=Array.from(help.matchAll(/^  (--[\w-]+)/gm),x=>x[1])
    assert.deepEqual(actual.sort(),flags.sort(),cmd)
    count+=actual.length
  }
  assert.equal(invoke(["--version"]),invoke(["--version"],0,"./gabbro"))
  const main=invoke(["--help"])
  for(const name of ["Gabbro","serve","launch"])assert(main.includes(name))
  for(const name of ["cluster","diagnose","start","stop","restart","--internal-worker"])invoke([name],2)
  assert.match(invoke(["--version"]),/^\d+\.\d+\.\d+\S*\n$/)
  invoke([],1);invoke(["bogus"],2);invoke(["stop","--no-wait"],2)
  invoke(["launch","notinstalled"],1)
  for(const flags of [["--invalid"],["--memory-guard-gb","nan"],["--memory-guard-gb","-1"],["--memory-guard","off","--memory-guard-gb","1"],["--log-level","bad"]])invoke(["serve",...flags],2)
  for(const flags of [["--port","65536"],["--embedding-batch-size","0"],["--max-image-side-length","-5"],["--host","0.0.0.0"],["--tls-cert","absent"],["--max-audio-upload-size","broken"]])invoke(["serve",...flags],1)
  assert.equal(invoke(["launch","claude_desktop"],1).includes("not enabled"),true)
  assert(!fs.existsSync(base+"/settings.json"))
  console.log("PASS CLI help for "+count+" options, parsing, invalid settings, excluded commands")
  const source=path.resolve(process.argv[2])
  const id=path.basename(source)
  const localModel=path.join(models,id)
  mkdir(localModel)
  for(const name of fs.readdirSync(source))fs.symlinkSync(path.join(source,name),path.join(localModel,name))
  const config=json(source+"/config.json")
  const loadBudgetGB=config.quantization.bits===4?25:20.5
  for(const [name,type] of [["legacy","qwen3"],["other","inkling2_loop"],["future","qwen4_future"],["wrong-size","qwen4_moe"],["wrong-bits","qwen4_moe"],["wrong-draft","qwen4_moe"]]){
    const dir=path.join(models,name)
    const quantization={...config.quantization}
    if(name==="wrong-bits")quantization.bits=6
    if(name==="wrong-draft")quantization["mtp.fc_hidden"]={bits:6}
    write(dir+"/config.json",JSON.stringify({...config,quantization,model_type:type,text_config:{...config.text_config,num_experts:name==="wrong-size"?64:256}}))
    for(const file of fs.readdirSync(source).filter(x=>x.endsWith(".safetensors")||x==="tiktoken.model"||x==="tokenizer_config.json"))
      fs.symlinkSync(path.join(source,file),path.join(dir,file))
    const result=spawnSync(bin,["--model",dir,"--lazy"],{env,encoding:"utf8",timeout:10000})
    assert.equal(result.status,1,result.stderr)
    assert.match(result.stderr,/Expected Qwen4-35B-A3B-oQ3e-mtp/)
  }
  const tools=invoke(["launch","list"]).split("\n").filter(x=>x.startsWith("  ")).map(x=>x.trim().split(" ")[0])
  assert.equal(tools.length,11)
  for(const tool of [...tools,"open"])write(mock+"/"+tool,'#!/bin/sh\nprintf "%s\\n" "$@"\nprintf "context=%s\\n" "$CLAUDE_CODE_MAX_CONTEXT_TOKENS"\n')
  for(const app of ["DeepSeek Harness","Claude"])mkdir(home+"/Applications/"+app+".app")
  write(base+"/settings.json",JSON.stringify({claude_code:{desktop_enabled:true},custom:"preserved"}))
  const fixture=http.createServer((req,res)=>{
    const info=[{id:"Text",model_alias:"Main",max_context_window:131072,model_type:"llm",max_tokens:4096},{id:"Vision",max_context_window:65536,model_type:"vlm"}]
    res.setHeader("Content-Type","application/json")
    res.end(JSON.stringify(req.url==="/health"?{default_model:"Text"}:{data:info,models:info}))
  })
  const api=await bind(fixture)
  try{
    for(const tool of tools){
      const args=["launch",tool,"--port",String(api),"--model","Main","--api-key","fake-token","--tools-profile","minimal"]
      if(tool==="claude")args.push("--opus","Vision","--cross-session")
      const r=await run(bin,[...args,"--","--model","passthrough","--","--help"],{env,timeout:10000})
      assert(r.stdout.includes("--model\npassthrough\n--\n--help"),tool)
      if(tool==="claude")assert(r.stdout.includes("context=65536"))
    }
    assert.equal(json(home+"/.pi/agent/settings.json").defaultModel,"Main")
    assert.equal(json(home+"/.openclaw/openclaw.json").tools.profile,"minimal")
    assert.equal(json(home+"/.copilot/providers.json").models.length,2)
    assert.match(read(home+"/.hermes/config.yaml"),/provider: gabbro/)
    assert.match(read(home+"/.dsh/profiles/web/cordis.patch.yml"),/llm-pi-ai/)
    assert(!read(home+"/.codex/config.toml").includes("fake-token"))
  }finally{fixture.close()}
  console.log("PASS all 11 launch adapters with fake processes and isolated settings")
  let port=await freePort(),tls=await freePort()
  const key=tmp+"/key.pem",cert=tmp+"/cert.pem"
  await run("/usr/bin/openssl",["req","-x509","-newkey","rsa:2048","-nodes","-days","1","-subj","/CN=localhost","-keyout",key,"-out",cert],{env})
  write(tmp+"/mcp.cjs",`
    require("readline").createInterface({input:process.stdin}).on("line",line=>{
      const {id,method}=JSON.parse(line)
      if(!id)return
      const result=method==="tools/list"?{tools:[{name:"echo",inputSchema:{type:"object"}}]}:
        method==="tools/call"?{content:[{type:"text",text:"hello"}]}:{protocolVersion:"2025-03-26"}
      console.log(JSON.stringify({id,result,jsonrpc:"2.0"}))
    })
  `)
  write(tmp+"/mcp.yml","servers:\n  mock:\n    transport: stdio\n    command: "+JSON.stringify(process.execPath)+"\n    args: ["+JSON.stringify(tmp+"/mcp.cjs")+"]\n")
  const url="http://127.0.0.1:"+port
  const flags=["--host","127.0.0.1,::1","--model-dir",models+","+tmp+"/extra","--headless","--log-level","debug","--api-key","fake-token","--max-image-upload-size","10MB","--max-audio-upload-size","1MB","--max-image-side-length","0","--embedding-batch-size","2","--max-concurrent-requests","3","--sse-keepalive-mode","comment","--memory-guard-gb",String(loadBudgetGB),"--paged-ssd-cache-dir",tmp+"/ssd","--paged-ssd-cache-max-size","512MB","--initial-cache-blocks","8","--hot-cache-max-size","4MB","--hot-cache-write-through","--mcp-config",tmp+"/mcp.yml","--hf-endpoint","https://example.invalid","--ms-endpoint","https://example.invalid","--no-hf-cache","--no-proxy","localhost","--tls-port",String(tls),"--tls-cert",cert,"--tls-key",key]
  await serve(flags,port,{GABBRO_PORT:"1234",GABBRO_HTTP_PROXY:"http://example.invalid"})
  const preconnect=net.createConnection({host:"127.0.0.1",port})
  const expired=new Promise((resolve,reject)=>{
    preconnect.once("error",reject)
    preconnect.once("end",resolve)
    preconnect.setTimeout(10000,()=>reject(Error("Idle preconnection was not reclaimed")))
    preconnect.resume()
  })
  try{
    await new Promise((ok,no)=>preconnect.once("connect",ok).once("error",no))
    const health=await fetch(url+"/health",{signal:AbortSignal.timeout(3000)})
    assert.equal((await health.json()).status,"healthy")
    await expired
    assert.equal((await (await fetch(url+"/health")).json()).status,"healthy")
  }finally{preconnect.destroy()}
  console.log("PASS idle preconnection expires without blocking other clients")
  const saved=json(base+"/settings.json")
  assert.equal(saved.server.port,port)
  assert.equal(saved.memory.memory_guard_tier,"custom")
  assert.equal(saved.memory.memory_guard_custom_ceiling_gb,loadBudgetGB)
  assert.equal(saved.model.model_dirs.length,2)
  assert.equal(saved.custom,"preserved")
  assert(!JSON.stringify(saved).includes("fake-token"))
  assert(!saved.network.http_proxy&&!saved.server.headless)
  assert.equal((await fetch(url+"/admin/dashboard")).status,404)
  assert.equal((await fetch(url+"/v1/models")).status,401)
  const headers={Authorization:"Bearer fake-token","Content-Type":"application/json"}
  const device=await fetch(url+"/admin/api/device-info",{headers})
  assert.equal(device.status,200)
  assert.deepEqual(await device.json(),{chip_name:"M1",chip_variant:"Max",memory_gb:64,gpu_cores:24,cpu_cores:10})
  const list=await (await fetch(url+"/v1/models",{headers})).json()
  for(const host of ["127.0.0.1","[::1]"]){
    const r=await run("/usr/bin/curl",["-qksSf","--noproxy","*","https://"+host+":"+tls+"/health"],{env,timeout:5000})
    assert.equal(JSON.parse(r.stdout).status,"healthy")
  }
  const inventory=await fetch(url+"/v1/models/status",{headers})
  assert(Array.isArray((await inventory.json()).models))
  const servers=await (await fetch(url+"/v1/mcp/servers",{headers})).json()
  assert.equal(servers.servers[0].transport,"stdio")
  const reply=await (await fetch(url+"/v1/mcp/execute",{method:"POST",headers,body:JSON.stringify({tool_name:"mock__echo",arguments:{}})})).json()
  assert.equal(reply.content[0].text,"hello")
  console.log("PASS HTTP + HTTPS/IPv4/IPv6, auth, headless, configuration precedence")
  {
    const updateChunk=chunk=>fetch(url+"/admin/api/global-settings",{
      method:"POST",headers,body:JSON.stringify({chunk,mtp_depth:0})
    })
    for(const chunk of [2048,4096,8192]) assert.equal((await updateChunk(chunk)).status,200)
    assert.equal((await updateChunk(8193)).status,400)
    assert.equal((await updateChunk(1024)).status,200)
    const benchmark=async profile=>fetch(url+"/admin/api/bench/start",{
      method:"POST",headers,body:JSON.stringify({model_id:id,context_profile:profile,
        prompt_lengths:[64,128],generation_length:4,batch_sizes:[],external:null})
    })
    for(const profile of ["missing","../code_python"]){
      assert.equal((await benchmark(profile)).status,400)
    }
    for(const profile of ["code_python","code_mixed","novel_en","novel_ja","novel_ko"]){
      const response=await benchmark(profile)
      const task=await response.json()
      assert.equal(response.status,200,task.detail)
      const endpoint=url+"/admin/api/bench/"+task.bench_id
      const stream=await (await fetch(endpoint+"/stream",{headers})).text()
      const events=stream.split("\n").filter(s=>s.startsWith("data: ")).map(s=>JSON.parse(s.slice(6)))
      assert.equal(events.find(e=>e.type==="done").status,"completed")
      assert.deepEqual(events.filter(e=>e.type==="result").map(e=>e.data.pp),[64,128])
      const results=await (await fetch(endpoint+"/results",{headers})).json()
      assert.equal(results.status,"completed")
      assert.deepEqual(results.results.map(e=>e.pp),[64,128])
      for(const row of results.results){
        assert.equal(row.chunk,1024)
        assert.deepEqual(row.depth_counts,[3,0,0,0])
        assert.equal(row.drafted,0)
        assert.equal(row.accepted,0)
      }
    }
    console.log("PASS throughput benchmark with five bundled corpora, SSE and separate state")
    const embeddings=await fetch(url+"/v1/embeddings",{method:"POST",headers,body:JSON.stringify({model:id,input:["a","b","c"]})})
    const encoded=await embeddings.json()
    assert.equal(encoded.data?.length,3,encoded.detail)
    assert.deepEqual(encoded.data.map(item=>item.index),[0,1,2])
    for(const {embedding} of encoded.data){
      assert.equal(embedding.length,2048)
      assert(Math.abs(Math.hypot(...embedding)-1)<1e-5)
    }
    const decision=await fetch(url+"/v1/decisions",{method:"POST",headers,body:JSON.stringify({
      model:id,input:"Paris",questions:[{name:"Country",type:"choice",choices:[{value:"France"},{value:"Italy"}]}]
    })})
    const answer=await decision.json()
    assert.equal(decision.status,200,answer.detail)
    const {choice,probabilities,confidence}=answer.answers[0]
    assert.deepEqual(probabilities.map(p=>p.value),["France","Italy"])
    assert(Math.abs(probabilities[0].probability+probabilities[1].probability-1)<2e-6)
    assert.equal(confidence,Math.max(...probabilities.map(p=>p.probability)))
    assert.equal(confidence,probabilities.find(p=>p.value===choice).probability)
    assert.deepEqual(list.data.map(x=>x.id),[id])
    const payload={model:id,mtp_depth:0,prompt:"Paris is the capital of",temperature:0,max_tokens:5}
    const infer=async(body=payload,extra={})=>{const r=await fetch(url+"/v1/completions",{method:"POST",headers:{...headers,...extra},body:JSON.stringify(body)})
      const data=await r.json();assert(r.ok,JSON.stringify(data));return data}
    const prompts=[1093,1042,67].map((length,index)=>({
      ...payload,mtp_depth:index===1?0:3,return_token_ids:true,cache_prompt:false,
      prompt:Array.from({length},(_,i)=>2000+index*3000+i)
    }))
    const serial=[]
    for(const body of prompts)serial.push(await infer(body))
    const blocker=await fetch(url+"/v1/completions",{method:"POST",headers,
      body:JSON.stringify({...prompts[0],return_token_ids:false,stream:true})})
    assert.equal(blocker.status,200)
    const packed=await Promise.all(prompts.map(body=>infer(body)))
    assert.match(await blocker.text(),/data: \[DONE\]/)
    for(const [i,response] of packed.entries()){
      assert.equal(response.metrics.packed_prefill_requests,prompts.length)
      assert.equal(response.metrics.packed_prefill_tokens,prompts[i].prompt.length-1)
      assert.equal(response.metrics.cached_tokens,0)
      assert.deepEqual(response.token_ids,serial[i].token_ids)
    }
    console.log("PASS packed prefill across unequal chunks, isolated MTP and serial token parity")
    const burst=prompts.map(body=>infer(body))
    const lead=await Promise.race(burst)
    assert.equal(lead.metrics.packed_prefill_requests,0)
    assert.equal(lead.metrics.packed_prefill_tokens,0)
    for(const [i,response] of (await Promise.all(burst)).entries()){
      if(response!==lead)assert.equal(response.metrics.packed_prefill_requests,prompts.length-1)
      assert.deepEqual(response.token_ids,serial[i].token_ids)
    }
    console.log("PASS first completion runs alone and the queued pair shares prefill")
    const first=await infer(),second=await infer()
    assert.equal(first.metrics.cached_tokens,0)
    assert(second.metrics.cached_tokens>0)
    assert.deepEqual(second.choices,first.choices)
    payload.mtp_depth=3
    const drafted=await infer()
    assert.equal(drafted.metrics.cached_tokens,0)
    payload.mtp_depth=0
    await stop()
    await serve(["--api-key","fake-token","--hot-cache-max-size","512MB"],port)
    const disk=await infer()
    assert.equal(disk.metrics.cached_tokens,first.usage.prompt_tokens)
    assert.deepEqual(disk.choices,first.choices)
    payload.mtp_depth=3
    const restored=await infer()
    assert.equal(restored.metrics.cached_tokens,drafted.usage.prompt_tokens)
    assert.deepEqual(restored.choices,drafted.choices)
    const shared=Array.from({length:1024},(_,i)=>1000+i)
    const branch=tail=>({...payload,prompt:[...shared,...tail],adaptive_mtp:false,return_token_ids:true})
    const left=branch([813,493,1527,328]),right=branch([350,311,402,813])
    const coldLeft=await infer({...left,cache_prompt:false})
    const coldRight=await infer({...right,cache_prompt:false})
    assert.equal(coldLeft.metrics.cached_tokens,0)
    assert.equal(coldRight.metrics.cached_tokens,0)
    assert.notDeepEqual(coldLeft.token_ids,coldRight.token_ids)
    assert.equal((await infer(branch([310,311]))).metrics.cached_tokens,0)
    const checkBranch=async(body,cold)=>{
      const result=await infer(body,{"X-Gabbro-Cache-Store":"off"})
      assert.equal(result.metrics.cached_tokens,shared.length)
      assert(result.metrics.gpu_windows>0)
      assert(result.metrics.drafted>0)
      assert.equal(result.metrics.mtp_trials[0],result.metrics.gpu_windows)
      assert.equal(result.metrics.mtp_hits.reduce((a,b)=>a+b),result.metrics.accepted)
      assert.deepEqual(result.token_ids,cold.token_ids)
    }
    await checkBranch(left,coldLeft)
    assert.equal((await (await fetch(url+"/api/status",{headers})).json()).cached_tokens,shared.length)
    await checkBranch(right,coldRight)
    await checkBranch(left,coldLeft)
    await stop()
    await serve(["--api-key","fake-token"],port)
    await checkBranch(right,coldRight)
    console.log("PASS partial MTP prefix reuse across branches and SSD restart")
    payload.mtp_depth=0
    await stop()
    await serve(["--api-key","fake-token","--no-cache"],port)
    assert.equal((await infer()).metrics.cached_tokens,0)
    assert.equal((await infer()).metrics.cached_tokens,0)
    const sampling={...payload,temperature:0.7,top_k:16,top_p:0.9,min_p:0.03,seed:42,
      repetition_penalty:1.1,presence_penalty:0.2,frequency_penalty:0.1,max_tokens:18,return_token_ids:true}
    const sampled=await infer(sampling)
    assert.equal(sampled.metrics.drafted,0)
    for(const depth of [1,2,3,4,5,6,7]){
      const verified=await infer({...sampling,mtp_depth:depth,adaptive_mtp:false})
      assert(verified.metrics.drafted>0)
      assert(verified.metrics.depth_counts[depth]>0)
      assert.equal(verified.metrics.mtp_trials.length,depth>3?7:3)
      assert.deepEqual(verified.token_ids,sampled.token_ids)
      assert.deepEqual(verified.choices,sampled.choices)
    }
    const lightning={...sampling,mtp_depth:7,adaptive_mtp:false,mtp_sampling:"rejection"}
    const stochastic=await infer(lightning)
    assert(stochastic.metrics.mtp_rejection_active && stochastic.metrics.depth_counts[7]>0)
    assert.deepEqual((await infer(lightning)).token_ids,stochastic.token_ids)
    const live=await fetch(url+"/admin/api/activity",{headers})
    const {decode}=await live.json()
    assert.equal(decode.decode_tokens,stochastic.usage.completion_tokens-1)
    assert.deepEqual(decode.mtp_hits,stochastic.metrics.mtp_hits)
    const greedyWide=await infer({...lightning,temperature:0})
    assert.equal(greedyWide.metrics.mtp_rejection_active,false)
    assert.deepEqual(greedyWide.token_ids,(await infer({...sampling,temperature:0})).token_ids)
    const autoWide=await infer({...sampling,mtp_depth:7,adaptive_mtp:true,mtp_strategy:"cost"})
    assert.deepEqual(autoWide.token_ids,sampled.token_ids)
    for(const strategy of ["default","cost"]){
      const verified=await infer({...sampling,mtp_depth:3,adaptive_mtp:true,mtp_strategy:strategy})
      assert.equal(verified.metrics.lookup_drafted,0)
      for(const depth of strategy==="cost"?[0,1,2,3]:[3])
        assert(verified.metrics.depth_counts[depth]>0, strategy+" missing depth "+depth)
      assert.deepEqual(verified.token_ids,sampled.token_ids,strategy)
    }
    for(const candidate of [42,43]){
      const copy={...sampling,prompt:[...Array(16).fill(42),candidate],logit_bias:{42:100},max_tokens:24}
      const serial=await infer(copy)
      assert.deepEqual(serial.token_ids,Array(copy.max_tokens).fill(42))
      const lookup=await infer({...copy,mtp_depth:3,adaptive_mtp:false})
      assert(lookup.metrics.lookup_drafted>0)
      assert.equal(lookup.metrics.lookup_accepted,candidate===42?lookup.metrics.lookup_drafted:0)
      assert.deepEqual(lookup.token_ids,serial.token_ids)
    }
    const repeated={...sampling,prompt:[1,2,3],logit_bias:{42:100},max_tokens:32}
    const copied=await infer({...repeated,mtp_depth:3,adaptive_mtp:false})
    assert.deepEqual(copied.token_ids,Array(repeated.max_tokens).fill(42))
    assert(copied.metrics.history_drafted>0)
    assert.equal(copied.metrics.history_drafted,copied.metrics.lookup_accepted)
    assert.equal(copied.metrics.mtp_hits.reduce((a,b)=>a+b),copied.metrics.accepted-copied.metrics.lookup_accepted)
    console.log("PASS adaptive, cost and accepted or rejected prompt continuations match serial sampling")
    if(fs.existsSync(path.join(root,"dflash2/model.safetensors"))){
      const result=await infer({...sampling,dflash_enabled:true,mtp_depth:3,adaptive_mtp:false})
      assert.equal(result.metrics.dflash_active,true)
      assert(result.metrics.drafted>0)
      assert.deepEqual(result.token_ids,sampled.token_ids)
      const greedy=await infer({...payload,dflash_enabled:true,mtp_depth:3,adaptive_mtp:false,return_token_ids:true})
      assert(greedy.metrics.accepted>0)
      assert.deepEqual(greedy.choices,first.choices)
      const block=await infer({...sampling,dflash_enabled:true,mtp_depth:7,adaptive_mtp:false})
      assert.deepEqual(block.token_ids,sampled.token_ids)
      assert(block.metrics.depth_counts[7]>0)
      assert(block.metrics.dflash_width>=65536 && block.metrics.dflash_width<=248320)
      const adaptive=await infer({...sampling,dflash_enabled:true,mtp_depth:7,adaptive_mtp:true,mtp_strategy:"cost"})
      assert.deepEqual(adaptive.token_ids,sampled.token_ids)
      assert(adaptive.metrics.drafted>0)
    }
    const conflict=await fetch(url+"/v1/completions",{method:"POST",headers,
      body:JSON.stringify({...payload,dmtp_enabled:true,dflash_enabled:true,mtp_depth:7})})
    assert.equal(conflict.status,400)
    assert.match(await conflict.text(),/Choose either DMTP or DFlash2/)
    if(fs.existsSync(path.join(root,"dmtp/model.safetensors"))){
      const draft={...sampling,dmtp_enabled:true,mtp_depth:7,adaptive_mtp:false}
      const block=await infer(draft)
      assert.equal(block.metrics.dmtp_active,true)
      assert.equal(block.metrics.dflash_active,false)
      assert.deepEqual(block.token_ids,sampled.token_ids)
      assert(block.metrics.depth_counts[7]>0)
      assert.equal(block.metrics.dflash_segments,block.metrics.depth_counts.reduce((a,b)=>a+b))
      const auto=await infer({...draft,adaptive_mtp:true})
      assert.deepEqual(auto.token_ids,sampled.token_ids)
      assert(auto.metrics.mtp_rounds>0 && auto.metrics.dmtp_rounds>0)
      const prompt=Array.from({length:24},(_,i)=>`x${i} = ${i}\n`).join("")
      const greedy={...payload,prompt,max_tokens:33,return_token_ids:true}
      const serial=await infer(greedy)
      const continued=await infer({...greedy,dmtp_enabled:true,mtp_depth:7,adaptive_mtp:false})
      assert.deepEqual(continued.token_ids,serial.token_ids)
      assert(continued.metrics.accepted>0)
      console.log("PASS DMTP joint verification, seeded sampling and adaptive MTP routing")
    }
    for(const budget of [0,2]){
      const r=await fetch(url+"/v1/chat/completions",{method:"POST",headers,body:JSON.stringify({
        model:id,messages:[{role:"user",content:"Compute 27*31."}],enable_thinking:true,
        thinking_budget_tokens:budget,mtp_depth:3,adaptive_mtp:false,max_tokens:10,return_token_ids:true})})
      const result=await r.json()
      assert(r.ok,JSON.stringify(result))
      assert.equal(result.token_ids.indexOf(248069),budget)
    }
    console.log("PASS real Qwen4 inference, RAM, SSD restart and disabled cache")
    await stop()
    await serve(["--api-key","fake-token","--memory-guard-gb","0.1"],port)
    const rejected=await fetch(url+"/v1/models/"+id+"/load",{method:"POST",headers,body:"{}"})
    assert.equal(rejected.status,400)
    assert.match(await rejected.text(),/Model load memory guard exceeded/)
    const idle=await (await fetch(url+"/api/status",{headers})).json()
    assert.equal(idle.ready,false)
    assert.equal(idle.mlx_bytes,0)
    assert.equal(idle.ple_resident_bytes,0)
    assert.equal(idle.memory_budget_bytes,Math.floor(0.1*2**30))
    assert.equal(idle.memory_headroom_bytes,idle.memory_budget_bytes)
    assert.equal(idle.mlx_cache_bytes,0)
    await stop()
    await serve(["--api-key","fake-token","--memory-guard-gb",String(loadBudgetGB)],port)
    assert.deepEqual((await infer()).choices,first.choices)
    console.log("PASS model load guard releases weights and permits recovery with a higher limit")
  }
}
check().then(async()=>{await stop();fs.rmSync(tmp,{recursive:true});console.log("PASS")}).catch(async e=>{await stop();console.error(tmp,e);process.exitCode=1})
