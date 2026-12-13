#!/usr/bin/env node
// Run from the repository. All subprocesses get an isolated HOME and config.
const assert=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path")
const {spawn,spawnSync,execFile}=require("node:child_process")
const {promisify}=require("node:util"),run=promisify(execFile)
const net=require("node:net"),http=require("node:http")
const root=path.resolve(".dev/cpp"),bin=root+"/server",tmp=fs.mkdtempSync(root+"/cli-check-")
const home=tmp+"/home",base=tmp+"/config",mock=tmp+"/bin",models=root+"/models"
const env={HOME:home,CFFIXED_USER_HOME:home,OMLX_BASE_PATH:base,TMPDIR:tmp,PATH:mock+":/usr/bin:/bin",NO_PROXY:"*",LC_ALL:"C"}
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
  const official=read("omlx/cli.py")
  const groups={"start":["--timeout","--no-wait"],"stop":["--timeout"],"restart":["--timeout","--no-wait"],"cluster plan":["--model","--model-size"]}
  for(const [,name,body] of official.matchAll(/(\w+)_parser\.add_argument\(\s*([\s\S]*?)\n    \)/g)){
    if(!body.startsWith('"--')||name==="lifecycle")continue
    let cmd=name.replace("cluster_","cluster ").replace("smoke","worker-smoke").replace("collective","collective-smoke").replace("pipeline","pipeline-smoke")
    let flag=body.split('"')[1]
    ;(groups[cmd]??=[]).push(flag)
    if(flag==="--hf-cache")groups[cmd].push("--no-hf-cache")
  }
  let count=0
  for(const [cmd,flags] of Object.entries(groups)){
    const help=invoke([...cmd.split(" "),"--help"])
    const actual=Array.from(help.matchAll(/^  (--[\w-]+)/gm),x=>x[1])
    assert.deepEqual(actual.sort(),flags.sort(),cmd)
    count+=actual.length
  }
  assert.equal(invoke(["--version"]),invoke(["--version"],0,"local/m1max/omlx"))
  const main=invoke(["--help"])
  for(const name of ["serve","start","stop","restart","launch","cluster","diagnose"])assert(main.includes(name))
  assert.match(invoke(["--version"]),/^\d+\.\d+\.\d+\S*\n$/)
  invoke([],1);invoke(["bogus"],2);invoke(["stop","--no-wait"],2)
  invoke(["cluster","status","--route-to","studio.local"],2)
  invoke(["cluster","plan","--model","test","--model-size","2GB"],2)
  invoke(["cluster","plan","--model","/nonexistent"],2)
  invoke(["launch","notinstalled"],1)
  invoke(["diagnose","invalid"],2)
  assert(invoke(["diagnose","menubar"]).includes("oMLX menubar diagnostics"))
  for(const flags of [["--invalid"],["--memory-guard-gb","nan"],["--memory-guard-gb","-1"],["--memory-guard","off","--memory-guard-gb","1"],["--log-level","bad"]])invoke(["serve",...flags],2)
  for(const flags of [["--port","65536"],["--embedding-batch-size","0"],["--max-image-side-length","-5"],["--host","0.0.0.0"],["--tls-cert","absent"],["--max-audio-upload-size","broken"]])invoke(["serve",...flags],1)
  assert.equal(invoke(["launch","claude_desktop"],1).includes("not enabled"),true)
  assert(!fs.existsSync(base+"/settings.json"))
  console.log("PASS CLI help for "+count+" options, parsing, invalid settings, diagnostics")
  const installed=tmp+"/Cellar/omlx/test/bin/omlx"
  mkdir(path.dirname(installed));fs.copyFileSync(bin,installed)
  fs.symlinkSync(root+"/lib",path.dirname(installed)+"/lib")
  write(mock+"/brew",'#!/bin/sh\nprintf "%s\\n" "$*"\n')
  for(const name of ["start","restart","stop"]){
    assert.equal(invoke([name,"--timeout","1",...(name=="stop"?[]:["--no-wait"])],0,installed).trim(),"services "+name+" omlx")
    invoke([name],1)
  }
  console.log("PASS Homebrew forwarding via doubles and source install lifecycle")
  const cluster=(cmd,...args)=>JSON.parse(invoke(["cluster",cmd,...args,"--json"]))
  assert(cluster("status","--route-to","127.0.0.1").node.recommended_working_set_bytes>0)
  assert.equal(cluster("worker-smoke").pong.type,"pong")
  assert.equal(cluster("collective-smoke").ranks[0].sum,3)
  const ranks=cluster("pipeline-smoke").ranks
  assert.equal(ranks[0].checksum,ranks[1].checksum)
  const plan=cluster("plan","--model-size","300GiB","--layers","80","--node","studio=256GiB","--node","mobile=128GiB","--reserve","1GiB")
  assert.equal(plan.assignments[1].start_layer,0)
  assert.equal(plan.assignments[0].end_layer,80)
  assert.equal(plan.cluster.target_context_tokens,8192)
  assert.equal(plan.model.total_weight_bytes,300*1024**3)
  assert(plan.assignments[0].layer_count>plan.assignments[1].layer_count)
  const localModel=models+"/Qwen3-0.6B-4bit"
  if(fs.existsSync(localModel))assert(cluster("plan","--model",localModel).model.total_weight_bytes>0)
  console.log("PASS cluster, checksum "+ranks[0].checksum)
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
    assert.match(read(home+"/.hermes/config.yaml"),/provider: omlx/)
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
  const flags=["--host","127.0.0.1,::1","--model-dir",models+","+tmp+"/extra","--headless","--log-level","debug","--api-key","fake-token","--max-image-upload-size","10MB","--max-audio-upload-size","1MB","--max-image-side-length","0","--embedding-batch-size","2","--max-concurrent-requests","3","--sse-keepalive-mode","comment","--memory-guard-gb","20.5","--paged-ssd-cache-dir",tmp+"/ssd","--paged-ssd-cache-max-size","512MB","--initial-cache-blocks","8","--hot-cache-max-size","4MB","--hot-cache-write-through","--mcp-config",tmp+"/mcp.yml","--hf-endpoint","https://example.invalid","--ms-endpoint","https://example.invalid","--no-hf-cache","--no-proxy","localhost","--tls-port",String(tls),"--tls-cert",cert,"--tls-key",key]
  await serve(flags,port,{OMLX_PORT:"1234",OMLX_HTTP_PROXY:"http://example.invalid"})
  const saved=json(base+"/settings.json")
  assert.equal(saved.server.port,port)
  assert.equal(saved.memory.memory_guard_tier,"custom")
  assert.equal(saved.memory.memory_guard_custom_ceiling_gb,20.5)
  assert.equal(saved.model.model_dirs.length,2)
  assert.equal(saved.custom,"preserved")
  assert(!JSON.stringify(saved).includes("fake-token"))
  assert(!saved.network.http_proxy&&!saved.server.headless)
  assert.equal((await fetch(url+"/admin/dashboard")).status,404)
  assert.equal((await fetch(url+"/v1/models")).status,401)
  const headers={Authorization:"Bearer fake-token","Content-Type":"application/json"}
  assert.equal((await fetch(url+"/admin/api/device-info",{headers})).status,200)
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
  if(fs.existsSync(localModel)){
    const updateChunk=chunk=>fetch(url+"/admin/api/global-settings",{
      method:"POST",headers,body:JSON.stringify({chunk})
    })
    for(const chunk of [2048,4096,8192]) assert.equal((await updateChunk(chunk)).status,200)
    assert.equal((await updateChunk(8193)).status,400)
    assert.equal((await updateChunk(1024)).status,200)
    const benchmark=async profile=>fetch(url+"/admin/api/bench/start",{
      method:"POST",headers,body:JSON.stringify({model_id:"Qwen3-0.6B-4bit",context_profile:profile,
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
        assert.deepEqual(row.depth_counts,[0,0,0,0])
        assert.equal(row.drafted,0)
        assert.equal(row.accepted,0)
      }
    }
    console.log("PASS throughput benchmark with five bundled corpora, SSE and separate state")
    const embeddings=await fetch(url+"/v1/embeddings",{method:"POST",headers,body:JSON.stringify({model:"Qwen3-0.6B-4bit",input:["a","b","c"]})})
    const encoded=await embeddings.json()
    assert.equal(encoded.data?.length,3,encoded.detail)
    assert.deepEqual(encoded.data.map(item=>item.index),[0,1,2])
    assert(list.data.some(x=>x.id==="Qwen3-0.6B-4bit"))
    const payload={model:"Qwen3-0.6B-4bit",prompt:"Paris is the capital of",temperature:0,max_tokens:5}
    const infer=async()=>{const r=await fetch(url+"/v1/completions",{method:"POST",headers,body:JSON.stringify(payload)})
      const data=await r.json();assert(r.ok,JSON.stringify(data));return data}
    const first=await infer(),second=await infer()
    assert.equal(first.metrics.cached_tokens,0)
    assert(second.metrics.cached_tokens>0)
    assert.deepEqual(second.choices,first.choices)
    await stop()
    await serve(["--api-key","fake-token"],port)
    const disk=await infer()
    assert.equal(disk.metrics.cached_tokens,first.usage.prompt_tokens)
    assert.deepEqual(disk.choices,first.choices)
    await stop()
    await serve(["--api-key","fake-token","--no-cache"],port)
    assert.equal((await infer()).metrics.cached_tokens,0)
    assert.equal((await infer()).metrics.cached_tokens,0)
    console.log("PASS real Qwen3 inference, RAM, SSD restart and disabled cache")
  }else console.log("SKIP inference: missing "+localModel)
}
check().then(async()=>{await stop();fs.rmSync(tmp,{recursive:true});console.log("PASS")}).catch(async e=>{await stop();console.error(tmp,e);process.exitCode=1})
