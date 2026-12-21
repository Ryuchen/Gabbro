// Adapt the upstream dashboard only where the native server has different capabilities.
(() => {
    const upstream = window.dashboard
    const zh = document.documentElement.lang.startsWith('zh')
    const label = (cn, en) => zh ? cn : en
    window.dashboard = function () {
        const panel = upstream()
        // The upstream form submits every field, including unsupported defaults.
        // Block edits we cannot persist instead of reporting a successful save.
        const supported = new Set(['model.model_dirs','scheduler.prefill_priority','auth.api_key','usage.usage_history','sampling.max_tokens',
            'sampling.max_context_window','sampling.temperature','sampling.repetition_penalty',
            'sampling.top_k','sampling.top_p'])
        function unsupported(settings) {
            const result = {}
            for (const section of ['server','tls','model','memory','scheduler','cache','sampling',
                    'mcp','logging','huggingface','network','auth','usage']) {
                for (const [field, value] of Object.entries(settings[section] || {})) {
                    const key = section + '.' + field
                    if (!supported.has(key) && key !== 'auth.sub_keys' && key !== 'huggingface.token_set') result[key] = JSON.stringify(value)
                }
            }
            return result
        }
        let baseline
        const load = panel.loadGlobalSettings, save = panel.saveGlobalSettings
        panel.loadGlobalSettings = async function () {
            await load.call(this)
            baseline = unsupported(this.globalSettings)
        }
        panel.saveGlobalSettings = async function () {
            if (!baseline) return
            const changes = Object.entries(unsupported(this.globalSettings))
                .filter(([key, value]) => value !== baseline[key]).map(([key]) => key)
            if (changes.length) {
                this.saveError = label('原生引擎暂不支持修改以下设置 ', 'Unsupported native settings · ') + changes.join(', ')
                return
            }
            return save.call(this)
        }
        // A native exec may finish between two health polls and invalidates the session.
        panel._restartServerPoll = function () {
            const deadline = Date.now() + 120000
            const check = async () => {
                try {
                    const response = await fetch('/health', {cache:'no-store',signal:AbortSignal.timeout(3000)})
                    if (response.status === 401) return location.assign('/admin')
                    if (response.ok) return location.reload()
                } catch (error) {
                    if (error.name !== 'TimeoutError' && error.name !== 'TypeError') throw error
                }
                if (Date.now() < deadline) setTimeout(check, 1000)
                else this.restartServer = {status:'error',message:window.t('settings.server.restart_status_timeout')}
            }
            setTimeout(check, 500)
        }
        const evaluate = panel.addToAccQueue
        panel.addToAccQueue = function () {
            const unavailable = ['humaneval','mbpp','livecodebench'].filter(k => this.accBenchmarks[k])
            if (unavailable.length) {
                const ask = label('原生引擎尚未接入代码执行沙箱，取消以下项目并继续？ ', 'No code sandbox is available. Deselect these tests and continue? ')
                if (!confirm(ask + unavailable.join(', '))) return
                for (const key of unavailable) this.accBenchmarks[key] = false
                if (!Object.values(this.accBenchmarks).some(Boolean)) {
                    this.accError = label('请选择至少一项非代码测试。', 'Select a non-code evaluation.')
                    return
                }
            }
            return evaluate.call(this)
        }
        const start = panel.startBenchmark
        panel.startBenchmark = function () {
            if (Object.values(this.benchBatchSizes).some(Boolean)) {
                if (!confirm(label('原生引擎只支持单请求测试。取消批处理选项并继续？',
                                   'The native engine supports single requests only. Deselect batches and continue?'))) return
                for (const size in this.benchBatchSizes) this.benchBatchSizes[size] = false
            }
            return start.call(this)
        }
        const skipped = panel.benchUploadSkippedLabel
        panel.benchUploadSkippedLabel = function (reason) {
            return reason === 'native' ? label('本次测试结果仅保存在本机。', 'Results stay on this Mac.') : skipped.call(this, reason)
        }
        return panel
    }

    async function request(url, data, method = data ? 'POST' : 'GET') {
        const response = await fetch(url, {method, headers:{'Content-Type':'application/json'}, body:JSON.stringify(data)})
        const value = await response.json()
        if (!response.ok) throw Error(value.detail || response.statusText)
        return value
    }
    const dialog = document.createElement('dialog')
    dialog.id = 'native-options'
    dialog.className = 'rounded-2xl bg-white text-neutral-900 border border-neutral-200 shadow-xl'
    dialog.style.cssText = 'margin:auto;width:min(92vw,26rem)'
    dialog.style.maxHeight = '90dvh'
    dialog.style.overflowY = 'auto'
    dialog.setAttribute('aria-labelledby', 'native-title')
    dialog.innerHTML = `
      <form class="p-4 space-y-3 text-sm">
        <h2 class="font-semibold text-lg" id="native-title">Gabbro · M1 Max</h2>
        <label class="flex items-center justify-between">${label('预填充分块','Prefill chunk')}
          <input required class="border rounded-lg px-3 py-2" type="number" min="32" max="8192" name="chunk"></label>
        <label class="flex items-center justify-between font-semibold">Lightning MTP
          <input type="checkbox" name="lightning"></label>
        <label class="flex items-center justify-between">${label('验证方式','Verification')}
          <select name="adaptive_mtp"><option value="true">${label('自适应','Adaptive')}</option>
            <option value="false">${label('固定深度','Fixed depth')}</option></select></label>
        <label class="flex items-center justify-between"><span id="native-depth"></span>
          <input required class="border rounded-lg px-3 py-2" type="number" min="1" max="7" name="mtp_depth"></label>
        <label class="flex items-center justify-between">${label('非零温度采样','Sampling above 0')}
          <select name="mtp_sampling"><option value="target">${label('目标模型','Target')}</option>
            <option value="rejection">${label('拒绝采样','Rejection')}</option></select></label>
        <label class="flex items-center justify-between">${label('自适应策略','Adaptive policy')}
          <select name="mtp_strategy"><option value="cost">Cost</option><option value="default">Default</option></select></label>
        <div id="native-stats" class="text-xs text-neutral-600 whitespace-pre-line"></div>
        <label class="flex items-center justify-between">${label('连续解码','Burst Decode')}
          <select name="burst_decode_mode"><option>off</option><option>light</option><option>balanced</option><option>aggressive</option></select></label>
        <label class="flex items-center justify-between">${label('GPU 保温间隔（秒，0 关闭）','GPU tick (s, 0 off)')}
          <input required type="number" min="0" max="60" step="0.05" name="gpu_keep_warm_interval"></label>
        <label class="flex items-center justify-between">${label('空闲保温时长（秒）','Idle window (s)')}
          <input required type="number" min="0" max="3600" name="gpu_keep_warm_idle_window"></label>
        <label class="flex items-center justify-between">${label('思考上限（-1 不限）','Thinking tokens (-1 unlimited)')}
          <input required type="number" min="-1" max="8192" name="thinking_budget_tokens"></label>
        <label class="flex items-center justify-between">${label('外部 DFlash2 草稿','DFlash2 draft')}
          <input type="checkbox" name="dflash_enabled"></label>
        <label class="flex items-center justify-between">ANE · ${label('本次运行','Current session')}
          <select class="border rounded-lg px-3 py-2" name="ane">
            <option value="off">${label('关闭','Off')}</option>
            <option value="prompt">${label('仅预填充','Prefill only')}</option>
            <option value="on">${label('开启','On')}</option>
          </select></label>
        <small class="text-neutral-500" id="native-tiles"></small>
        <p role="status" class="text-neutral-500 text-xs whitespace-pre-line"></p>
        <div class="flex items-center justify-end gap-3">
          <button type="button" class="mr-auto text-neutral-600">${label('清空缓存','Clear cache')}</button>
          <button type="button" class="px-3 py-2">${label('关闭','Close')}</button>
          <button type="submit" class="bg-neutral-900 text-white rounded-lg px-4 py-2">${label('保存','Save')}</button>
        </div>
      </form>`
    document.body.append(dialog)
    const form = dialog.querySelector('form'), fields = form.elements
    const message = dialog.querySelector('p')
    const stats = form.querySelector('#native-stats')
    let timer
    async function refresh() {
        try {
            const {active_models, decode} = await request('/admin/api/activity')
            const rounds = decode.depth_counts.reduce((a, b) => a + b, 0)
            const live = active_models.total_active_requests > 0
            const rate = decode.drafted ? (100 * decode.accepted / decode.drafted).toFixed(1) + '%' : '—'
            const source = decode.dmtp_active ? 'DMTP' : decode.dflash_active ? 'DFlash2' :
                decode.drafted ? 'Lightning MTP' : label('单步', 'Serial')
            stats.textContent = rounds ? [
                (live ? label('生成中','Live') : label('上次生成','Last request')) + ' · ' + source,
                label('接受率 ','Accepted ') + rate + ' · ' + (decode.decode_tokens / rounds).toFixed(2) + label(' 词元/轮',' tokens/round'),
                label('草稿 ','Draft ') + decode.draft_wall_ms.toFixed(1) + ' ms · ' +
                    label('验证 ','Verify ') + decode.verify_wall_ms.toFixed(1) + ' ms'
            ].join('\n') : live ? label('预填充中…','Prefilling…') : label('暂无解码数据','No decode data yet')
        } catch (e) { stats.textContent = e.message }
        if (dialog.open) timer = setTimeout(refresh, 1000)
    }
    dialog.onclose = () => clearTimeout(timer)
    function sync(event) {
        const {lightning, dflash_enabled: flash, adaptive_mtp: adaptive} = fields
        if (event?.target === flash && flash.checked) lightning.checked = false
        if (event?.target === lightning && lightning.checked) flash.checked = false
        adaptive.disabled = fields.mtp_depth.disabled = !lightning.checked && !flash.checked
        fields.mtp_sampling.disabled = !lightning.checked
        fields.mtp_strategy.disabled = adaptive.disabled || adaptive.value === 'false'
        form.querySelector('#native-depth').textContent = adaptive.value === 'true' ?
            label('最大候选数','Max proposals') : label('固定候选数','Proposals')
    }
    form.onchange = sync
    const [clear, cancel, save] = form.querySelectorAll('button')
    const tune = document.createElement('button')
    tune.type = 'button'
    tune.className = 'text-sm font-medium text-neutral-700 underline'
    const title = label('比较三种 ANE 模式', 'Compare ANE modes')
    tune.textContent = title
    message.before(tune)
    let tuning = null
    tune.onclick = async () => {
        if (tuning) {
            tune.disabled = true
            try { await request(tuning + 'cancel', {}) }
            catch (e) { message.textContent = e.message }
            finally { tune.disabled = false }
            return
        }
        try {
            save.disabled = clear.disabled = cancel.disabled = tune.disabled = true
            message.textContent = label('正在预热，使用已保存的分块和 MTP 设置…', 'Warming up with saved MTP and chunk settings…')
            const run = await request('/admin/api/bench/ane-tune/start', {
                model_id:form.dataset.model, backend:'native_mtp', sequence_length:1024, repeats:2
            })
            tuning = '/admin/api/bench/ane-tune/' + encodeURIComponent(run.tuning_id) + '/'
            tune.textContent = label('取消测试','Cancel test')
            tune.disabled = false
            let data = run
            while (data.status === 'running') {
                if (data.completed) message.textContent = data.completed + ' / ' + data.total
                await new Promise(resolve => setTimeout(resolve, 750))
                data = await request(tuning + 'results')
            }
            if (data.status === 'error') throw Error(data.error)
            if (data.status === 'cancelled') {
                message.textContent = label('测试已取消','Test cancelled')
                return
            }
            const modeLabel = mode => Array.from(fields.ane.options).find(o => o.value === mode)?.text
            message.textContent = [label('预填充 / 生成（token/s）· 峰值 MLX 内存 · 进程能耗',
                'Prefill / decode (tok/s) · peak Metal memory · process energy'),
                ...data.results.map(r => [modeLabel(r.mode), r.pp_tps.toFixed(1)+' / '+r.tg_tps.toFixed(1),
                    (r.peak_memory_bytes / 2**30).toFixed(1)+' GiB',
                    r.process_energy_nj == null ? '—' : (r.process_energy_nj / 1e9).toFixed(2)+' J',
                    r.consistent ? '' : label('输出不一致','Token mismatch')].join('  ')),
                data.recommended_mode ? label('本次耗时最短，尚未应用 · ','Fastest, not applied · ') + modeLabel(data.recommended_mode)
                    : label('没有一致的结果','No consistent result')].join('\n')
        } catch (e) { message.textContent = e.message }
        finally {
            tuning = null
            tune.textContent = title
            save.disabled = clear.disabled = cancel.disabled = tune.disabled = false
        }
    }
    dialog.oncancel = event => { if (cancel.disabled) event.preventDefault() }
    cancel.onclick = () => dialog.close()
    clear.onclick = async () => {
        if (!confirm(label('清空前缀和 PLE 热点缓存？', 'Clear prefix and PLE caches?'))) return
        try {
            await request('/api/cache', undefined, 'DELETE')
            message.textContent = label('缓存已清空', 'Cache cleared')
        } catch (e) { message.textContent = e.message }
    }
    form.onsubmit = async event => {
        event.preventDefault()
        save.disabled = true
        try {
            const mode = fields.ane.value
            await request('/admin/api/global-settings', {chunk:fields.chunk.valueAsNumber,
                burst_decode_mode:fields.burst_decode_mode.value,
                gpu_keep_warm_interval:fields.gpu_keep_warm_interval.valueAsNumber,
                gpu_keep_warm_idle_window:fields.gpu_keep_warm_idle_window.valueAsNumber,
                thinking_budget_tokens:fields.thinking_budget_tokens.valueAsNumber,
                dflash_enabled:fields.dflash_enabled.checked,
                mtp_strategy:fields.mtp_strategy.value,
                mtp_sampling:fields.mtp_sampling.value,
                mtp_depth:fields.mtp_depth.disabled ? 0 : fields.mtp_depth.valueAsNumber,
                adaptive_mtp:fields.adaptive_mtp.value === 'true' })
            if (mode !== form.dataset.mode) {
                await request('/api/ane', {enabled:mode !== 'off', prompt_only:mode === 'prompt'})
            }
            dialog.close()
        } catch (e) { message.textContent = e.message }
        finally { save.disabled = false }
    }
    window.openNativeOptions = async () => {
        tune.hidden = true
        dialog.showModal()
        stats.textContent = label('加载中…','Loading…')
        refresh()
        message.textContent = ''
        save.disabled = true
        try {
            const settings = await request('/admin/api/global-settings')
            const status = await request('/api/status')
            fields.chunk.value = settings.chunk
            fields.burst_decode_mode.value = settings.burst_decode_mode
            fields.gpu_keep_warm_interval.valueAsNumber = settings.gpu_keep_warm_interval
            fields.gpu_keep_warm_idle_window.valueAsNumber = settings.gpu_keep_warm_idle_window
            fields.thinking_budget_tokens.valueAsNumber = settings.thinking_budget_tokens
            fields.dflash_enabled.checked = settings.dflash_enabled
            fields.mtp_strategy.value = settings.mtp_strategy
            fields.lightning.checked = !settings.dflash_enabled && settings.mtp_depth > 0
            fields.mtp_sampling.value = settings.mtp_sampling
            fields.mtp_depth.value = settings.mtp_depth || 3
            fields.adaptive_mtp.value = String(settings.adaptive_mtp)
            sync()
            fields.ane.value = form.dataset.mode = status.ane_mode
            form.querySelector("#native-tiles").textContent = status.ane_fw_tiles ?
                label("MTP 预填充支持四槽 ANE 流水线","Four-slot ANE pipeline available for MTP prefill") : ""
            form.dataset.model = status.active_model
            tune.hidden = !status.ready || !settings.mtp_depth || !status.active_model?.toLowerCase().includes('qwen4')
            save.disabled = false
        } catch (e) { message.textContent = e.message }
    }
    if (location.hash === '#native') window.openNativeOptions()
})()
