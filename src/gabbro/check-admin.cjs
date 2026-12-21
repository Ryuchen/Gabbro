// Run only against a fresh server copy with independent state and a temporary home.
const fs = require('node:fs')
const path = require('node:path')
const {spawn} = require('node:child_process')
const {once} = require('node:events')
const assert = require('node:assert/strict')
const {randomBytes} = require('node:crypto')
const {deflateSync} = require('node:zlib')
const runtime = path.resolve(__dirname, '../../.dev/cpp')
const model = path.resolve(process.argv[2])
const model_id = path.basename(model)
const key = randomBytes(32).toString('hex')
const wait = ms => new Promise(resolve => setTimeout(resolve, ms))

async function run(temp) {
    for (const dir of ['models', 'home', 'tmp']) fs.mkdirSync(path.join(temp,dir))
    for (const file of ['lib','eval-data',...fs.readdirSync(runtime).filter(x=>x.endsWith('.metallib'))])
        fs.symlinkSync(path.join(runtime,file), path.join(temp,file))
    fs.cpSync(path.join(runtime,'web'),path.join(temp,'web'),{recursive:true})
    fs.copyFileSync(path.join(runtime,'gabbro'),path.join(temp,'server'))
    fs.writeFileSync(path.join(temp,'key'),key,{mode:0o600})
    const listener = require('node:net').createServer()
    listener.listen(0,'127.0.0.1')
    await once(listener,'listening')
    const port = listener.address().port
    listener.close()
    await once(listener,'close')
    const home = path.join(temp,'home')
    let probes=0
    const child = spawn(path.join(temp,'server'),['--model',model,'--port',String(port),
        '--desktop-home',home,'--key-file',path.join(temp,'key')],{
        cwd:temp,env:{HOME:home,CFFIXED_USER_HOME:home,TMPDIR:path.join(temp,'tmp'),PATH:'/usr/bin:/bin'}
    })
    let logs=''
    child.stderr.on('data',data=>{logs=(logs+data).slice(-2000)})
    const exit = once(child,'close')
    const base = 'http://127.0.0.1:'+port
    async function request(route,body,method=body?'POST':'GET',status=200,headers={}) {
        const response = await fetch(base+(route.startsWith('/')?route:'/admin/api/'+route),{
            method,headers:{...headers,Authorization:'Bearer '+key,'Content-Type':'application/json'},
            body:JSON.stringify(body),signal:AbortSignal.timeout(90000)
        })
        assert.equal(response.status,status,method+' '+route+' returned '+response.status)
        if(route.endsWith('/stream'))
            return (await response.text()).trim().split('\n\n').map(l=>JSON.parse(l.slice(6)))
        return response.json()
    }
    try {
        const deadline=Date.now()+120000
        while(!logs.includes('ready at '+base+'/v1')){
            if(child.exitCode!==null || Date.now()>deadline) throw Error('Startup failed '+logs)
            await wait(100)
        }
        const login=(candidate,target)=>fetch(base+'/admin/auto-login?'+new URLSearchParams({
            key:candidate,redirect:target
        }),{redirect:'manual'})
        assert.equal((await login(key,'https://example.com/')).status,400)
        assert.equal((await login(key,'/admin/chat?x=1\r\nX-Test: injection')).status,400)
        const rejected=await login('different','/admin/chat')
        assert.equal(rejected.headers.get('location'),'/admin')
        assert.equal(rejected.headers.get('set-cookie'),null)
        const accepted=await login(key,'/admin/chat')
        assert.equal(accepted.status,302)
        assert.equal(accepted.headers.get('location'),'/admin/chat')
        const cookie=accepted.headers.get('set-cookie').split(';')[0]
        assert.equal(cookie.split('=')[0],'gabbro_session')
        assert.equal((await fetch(base+'/admin/api/models',{headers:{cookie}})).status,200)
        for(const route of ['/admin/dashboard','/admin/chat']){
            const page=await fetch(base+route,{headers:{cookie},redirect:'manual'})
            assert.equal(page.status,200,route)
            const html=await page.text()
            assert.match(html,/Gabbro/)
            if(route==='/admin/dashboard'){
                const assets=['css/dashboard.css','js/dashboard.js','js/native.js','js/lucide.min.js']
                await Promise.all(assets.map(async file=>{
                    const response=await fetch(base+'/admin/static/'+file,{headers:{cookie}})
                    assert.equal(response.status,200,file)
                    if(file==='js/native.js') assert.match(await response.text(),/Lightning MTP/)
                    else await response.arrayBuffer()
                }))
                for(const bits of [3,4])assert.ok(html.includes(`mlx-community/Qwen4-35B-A3B-oQ${bits}e-mtp`))
                assert.doesNotMatch(html,/inkling2_loop|setModelsTab\('quantizer'\)|dflashDraftModelCandidates/)
            }
            assert.doesNotMatch(html,/gpu_power_limit|qwen35_ane_prefill|oq_a8_prefill|activation_fp16_enabled/)
            for(const [,attrs,script] of html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/gi)){
                if(script.trim() && !/json|module/.test(attrs)) new (require('node:vm').Script)(script,{filename:route})
            }
            assert.doesNotMatch(html,/js\/cluster\.js|\/api\/(cluster|update-check|prefill-helper|transformers-runtime)/)
        }
        for(const route of ['/api/cluster/node_id','/admin/api/cluster/deployments','/admin/api/update-check']){
            assert.equal((await fetch(base+route,{headers:{cookie}})).status,404,route)
        }
        await request('hf/download',{repo_id:'mlx-community/Qwen3-0.6B-4bit'},'POST',400)
        console.log('PASS Gabbro dashboard, chat and removed routes')
        async function filterAudio(bytes,status){
            const form=new FormData()
            form.set('model','native-filter')
            form.set('file',new Blob([bytes],{type:'audio/wav'}),'sample.wav')
            const response=await fetch(base+'/v1/audio/process',{
                method:'POST',headers:{Authorization:'Bearer '+key},body:form,signal:AbortSignal.timeout(10000)
            })
            assert.equal(response.status,status)
            const data=Buffer.from(await response.arrayBuffer())
            if(status===200) assert.equal(data.toString('ascii',0,4),'RIFF')
            assert.deepEqual(fs.readdirSync(path.join(temp,'tmp')).filter(p=>p.startsWith('audio.')),[])
        }
        const silence=Buffer.alloc(44+3200)
        silence.write('RIFF',0)
        silence.write('WAVEfmt ',8)
        silence.write('data',36)
        for(const [offset,value] of [[4,silence.length-8],[16,16],[24,16000],[28,32000],[40,3200]]) silence.writeUInt32LE(value,offset)
        for(const [offset,value] of [[20,1],[22,1],[32,2],[34,16]]) silence.writeUInt16LE(value,offset)
        await filterAudio(silence,200)
        await filterAudio(Buffer.from('invalid audio'),400)
        console.log('PASS audio staging cleanup after success and decode failure')
        const defaults=await request('global-settings/defaults')
        const settings=await request('global-settings')
        assert.equal(settings.chunk,defaults.chunk)
        assert.equal(settings.scheduler.max_concurrent_requests,1)
        assert.equal(settings.sampling.max_context_window,262144)
        await request('global-settings',{sampling_max_context_window:262145},'POST',400)
        assert.equal(settings.system.total_memory_bytes,64*2**30)
        const native={mtp_depth:7,mtp_sampling:'rejection',mtp_strategy:'default',burst_decode_mode:'balanced',gpu_keep_warm_interval:0.5,
          gpu_keep_warm_idle_window:5,thinking_budget_tokens:128}
        const change={...native,chunk:512,sampling_top_p:0.75,adaptive_mtp:false}
        const updated=await request('global-settings',change)
        for(const [key,value] of Object.entries(native)) assert.equal(updated[key],value)
        for(const invalid of [{mtp_depth:8},{mtp_sampling:"unknown"},{burst_decode_mode:"bad"},{gpu_keep_warm_interval:0.001},{thinking_budget_tokens:-2}])
          await request('global-settings',invalid,'POST',400)
        assert.equal(updated.chunk,512)
        assert.equal(updated.sampling.top_p,0.75)
        assert.equal(updated.adaptive_mtp,false)
        await request('global-settings',{chunk:256,sampling_top_p:2},'POST',400)
        const afterFailure=await request('global-settings')
        assert.equal(afterFailure.chunk,512)
        assert.equal(afterFailure.sampling.top_p,0.75)
        await request('global-settings',{chunk:settings.chunk,mtp_depth:settings.mtp_depth,mtp_sampling:settings.mtp_sampling,sampling_top_p:settings.sampling.top_p,adaptive_mtp:settings.adaptive_mtp})
        const dir=path.join(temp,'other-models')
        fs.mkdirSync(path.join(dir,'sample'),{recursive:true})
        const sample=path.join(dir,'sample')
        fs.copyFileSync(path.join(model,'config.json'),path.join(sample,'config.json'))
        for(const file of fs.readdirSync(model).filter(x=>x.endsWith('.safetensors')||x==='tiktoken.model'||x==='tokenizer_config.json'))
            fs.writeFileSync(path.join(sample,file),'invalid')
        const modelSettings='models/'+model_id+'/settings'
        await request(modelSettings,{model_alias:'sample'},'PUT')
        const persisted=path.join(temp,'state',String(port),'settings.json')
        const snapshot=fs.readFileSync(persisted,'utf8')
        await request('global-settings',{model_dirs:[dir],chunk:256},'POST',400)
        assert.equal(fs.readFileSync(persisted,'utf8'),snapshot)
        const unchanged=await request('global-settings')
        assert.deepEqual(unchanged.model.model_dirs,settings.model.model_dirs)
        assert.equal(unchanged.chunk,settings.chunk)
        assert.ok(!(await request('models')).models.some(m=>m.id==='sample'))
        await request(modelSettings,{model_alias:''},'PUT')
        console.log('PASS model alias collision leaves settings and live registry unchanged')
        await request('global-settings',{model_dirs:[dir]})
        assert.ok((await request('models')).models.some(m=>m.id==='sample'))
        await request('hf/models/sample',undefined,'DELETE',404)
        await request('models/'+model_id+'/load',{})
        await request('models/sample/load',{},'POST',400)
        assert.equal((await request('/api/status')).active_model,model_id)
        await request('global-settings',{model_dirs:settings.model.model_dirs,idle_timeout_seconds:1})
        await request('models/'+model_id+'/load',{})
        const until=Date.now()+6000
        while((await request('/api/status')).ready){
            if(Date.now()>until) throw Error('Idle unload timed out')
            await wait(200)
        }
        const released=await request('/api/status')
        assert.equal(released.mlx_bytes,0)
        assert.equal(released.mlx_cache_bytes,0)
        assert.equal(released.cached_tokens,0)
        assert.ok(released.footprint_bytes>0)
        await request('global-settings',{idle_timeout_seconds:null})
        await request('models/'+model_id+'/load',{})
        console.log('PASS model directories, deletion guard and idle unload')

        const desktop=path.join(home,'Library/Application Support/Claude/claude_desktop_config.json')
        fs.mkdirSync(path.dirname(desktop),{recursive:true})
        fs.writeFileSync(desktop,'{ "theme": "dark", "deploymentMode": "1p" }\n')
        await request('global-settings',{claude_code_desktop_enabled:true,sampling_top_p:2},'POST',400)
        assert.equal(JSON.parse(fs.readFileSync(desktop)).deploymentMode,'1p')
        // Force the final rename to fail after the desktop profile has been staged.
        const config=path.join(temp,'state',String(port),'settings.json')
        const prior=fs.readFileSync(desktop,'utf8')
        fs.renameSync(config,config+'.old')
        fs.mkdirSync(config)
        try {
            await request('global-settings',{claude_code_desktop_enabled:true},'POST',500)
            assert.equal(fs.readFileSync(desktop,'utf8'),prior)
            assert.equal((await request('claude-desktop/status')).configured,false)
            assert.equal((await request('global-settings')).claude_code?.desktop_enabled??false,false)
            assert.deepEqual(fs.readdirSync(path.dirname(config)).filter(n=>n.startsWith('.gabbro-config-')),[])
        } finally {
            fs.rmdirSync(config)
            fs.renameSync(config+'.old',config)
        }
        for(const [op,expected] of [['configure',true],['restore',false]])
            assert.equal((await request('claude-desktop/'+op,{})).configured,expected)
        assert.deepEqual(JSON.parse(fs.readFileSync(desktop)),{theme:'dark',deploymentMode:'1p'})
        const recipe='models/'+model_id+'/settings/recipe'
        const encode=data=>'gabbro-recipe:1:'+deflateSync(JSON.stringify(data)).toString('base64url')
        const applied=await request(recipe,{recipe:encode({temperature:0.2,mocked:true})})
        assert.equal(applied.settings.temperature,0.2)
        assert.equal(applied.skipped[0].feature,'mocked')
        await request(recipe,{recipe:encode({a:'x'.repeat(16384)})},'POST',400)
        assert.equal((await request('web-search/test',{provider:'brave'})).error.code,'missing_api_key')
        assert.deepEqual((await request('upload/tasks')).tasks,[])
        console.log('PASS desktop rollback, recipe validation and credential checks')

        await request('bench/ane-tune/start',{model_id,sequence_length:1025},'POST',400)
        const bench='bench/accuracy/'
        const cases='arc_challenge truthfulqa winogrande hellaswag mmlu cmmlu jmmlu kmmlu mmlu_pro safetybench bbq mathqa gsm8k'.split(' ')
        const benchmarks=Object.fromEntries(cases.map(name=>[name,1]))
        const job=await request(bench+'queue/add',{model_id,benchmarks})
        const events=await request(bench+job.current_bench_id+'/stream')
        assert.equal(events.at(-1).type,'done')
        const results=(await request(bench+'results')).results
        assert.deepEqual(results.map(r=>r.benchmark).sort(),cases.sort())
        for(const r of results) assert.equal(r.question_results.length,1)
        const probe=await request('bench/context/start',{model_id,target_tokens:32768})
        const prefix='bench/context/'+probe.bench_id+'/'
        await request(prefix+'cancel',{})
        assert.equal((await request(prefix+'stream')).at(-1).type,'error')
        assert.equal((await request(prefix+'results')).status,'cancelled')
        console.log('PASS 13 dataset readers, progress and context cancellation')

        const prompt={messages:[{role:'user',content:'Hello'}],max_tokens:5}
        const reply=await request('/v1/chat/completions',prompt)
        assert.ok(reply.usage.prompt_tokens_per_second>0)
        assert.ok(reply.usage.time_to_first_token>0)
        assert.ok(reply.usage.generation_tokens_per_second>0)
        const repeat=await request('/v1/chat/completions',prompt)
        const usage2=repeat.usage
        assert.equal(usage2.prompt_tokens_details.cached_tokens,repeat.metrics.cached_tokens)
        await request('/v1/chat/completions',{...prompt,kv_cache_bits:12},'POST',400)
        const packed=await request('/v1/chat/completions',{...prompt,kv_cache_bits:8})
        assert.equal(packed.metrics.cached_tokens,0)
        assert.ok(packed.usage.completion_tokens>0)
        const bypass=await request('/v1/chat/completions',prompt,'POST',200,{'X-Gabbro-Cache':'OFF','X-Gabbro-Cache-Store':'on'})
        assert.equal(bypass.metrics.cached_tokens,0)
        const readOnly={'X-Gabbro-Cache-Store':'off'}
        assert.equal((await request('/v1/chat/completions',prompt,'POST',200,readOnly)).metrics.cached_tokens,usage2.prompt_tokens)
        const other={...prompt,messages:[{role:'user',content:'No cache entry'}]}
        await request('/v1/chat/completions',other,'POST',200,readOnly)
        assert.equal((await request('/v1/chat/completions',other)).metrics.cached_tokens,0)
        const computed=usage2.prompt_tokens-usage2.prompt_tokens_details.cached_tokens
        assert.ok(Math.abs(computed-usage2.prompt_tokens_per_second*usage2.prompt_eval_duration)<0.1)
        assert.equal(usage2.prompt_tokens_details.cached_tokens,usage2.prompt_tokens)
        await request('/v1/chat/completions',{...prompt,messages:[{role:'user',content:'Other'}]})
        assert.equal((await request('/v1/chat/completions',prompt)).metrics.cached_tokens,usage2.prompt_tokens)
        await request('/api/cache',undefined,'DELETE')
        assert.equal((await request('/v1/chat/completions',prompt)).metrics.cached_tokens,0)
        console.log('PASS branch reuse and explicit prefix eviction')
        const usage=(await request('usage?range=7d')).totals
        const count=(await request('stats')).total_requests
        assert.ok(count>0)
        await request('stats/clear-alltime',{})
        assert.equal((await request('stats?scope=alltime')).total_requests,0)
        assert.equal((await request('stats')).total_requests,count)
        assert.deepEqual((await request('usage?range=7d')).totals,usage)
        console.log('PASS independent session, lifetime and usage counters')
    } finally {
        child.kill()
        await exit
    }
}
async function main(){
    assert.ok(fs.existsSync(path.join(model,'config.json')),'Provide a local Qwen4-35B-A3B-oQ3e-mtp directory')
    const temp=fs.mkdtempSync(path.join(runtime,'tmp/admin-'))
    try { await run(temp) } finally { fs.rmSync(temp,{recursive:true,force:true}) }
}
main().catch(error=>{console.error(error);process.exitCode=1})
