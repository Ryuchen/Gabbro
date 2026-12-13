// Adapt the upstream dashboard only where the native server has different capabilities.
(() => {
    const upstream = window.dashboard
    const zh = document.documentElement.lang.startsWith('zh')
    const label = (cn, en) => zh ? cn : en
    window.dashboard = function () {
        const panel = upstream()
        for (const name of ['checkForUpdate', 'startUpdateCheckTimer', 'fetchClaudeDesktopStatus',
                            'loadAccState', 'loadCtxBenchState']) {
            panel[name] = () => {}
        }
        // The upstream form submits every field, including unsupported defaults.
        // Block edits we cannot persist instead of reporting a successful save.
        const supported = new Set(['auth.api_key','usage.usage_history','sampling.max_tokens',
            'sampling.max_context_window','sampling.temperature','sampling.repetition_penalty',
            'sampling.top_k','sampling.top_p'])
        function unsupported(settings) {
            const result = {}
            for (const section of ['server','tls','model','memory','scheduler','cache','sampling',
                    'mcp','logging','huggingface','network','auth','usage']) {
                for (const [field, value] of Object.entries(settings[section] || {})) {
                    const key = section + '.' + field
                    if (!supported.has(key) && key !== 'auth.sub_keys') result[key] = JSON.stringify(value)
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
    dialog.setAttribute('aria-labelledby', 'native-title')
    dialog.innerHTML = `
      <form class="p-6 space-y-4 text-sm">
        <h2 class="font-semibold text-lg" id="native-title">oMLX Native · M1 Max</h2>
        <label class="flex items-center justify-between">${label('预填充分块','Prefill chunk')}
          <input required class="border rounded-lg px-3 py-2" type="number" min="32" max="1024" name="chunk"></label>
        <label class="flex items-center justify-between">${label('MTP 验证深度','MTP depth')}
          <input required class="border rounded-lg px-3 py-2" type="number" min="0" max="3" name="mtp_depth"></label>
        <label class="flex items-center justify-between">${label('自适应 MTP','Adaptive MTP')}
          <input type="checkbox" name="adaptive_mtp"></label>
        <label class="flex items-center justify-between">ANE · ${label('本次运行','Current session')}
          <select class="border rounded-lg px-3 py-2" name="ane">
            <option value="off">${label('关闭','Off')}</option>
            <option value="prompt">${label('仅预填充','Prefill only')}</option>
            <option value="on">${label('开启','On')}</option>
          </select></label>
        <p role="status" class="text-neutral-500 text-xs"></p>
        <div class="flex items-center justify-end gap-3">
          <button type="button" class="mr-auto text-neutral-600">${label('清空缓存','Clear cache')}</button>
          <button type="button" class="px-3 py-2">${label('关闭','Close')}</button>
          <button type="submit" class="bg-neutral-900 text-white rounded-lg px-4 py-2">${label('保存','Save')}</button>
        </div>
      </form>`
    document.body.append(dialog)
    const form = dialog.querySelector('form'), fields = form.elements
    const message = dialog.querySelector('p')
    const [clear, cancel, save] = form.querySelectorAll('button')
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
                mtp_depth:fields.mtp_depth.valueAsNumber, adaptive_mtp:fields.adaptive_mtp.checked})
            if (mode !== form.dataset.mode) {
                await request('/api/ane', {enabled:mode !== 'off', prompt_only:mode === 'prompt'})
            }
            dialog.close()
        } catch (e) { message.textContent = e.message }
        finally { save.disabled = false }
    }
    window.openNativeOptions = async () => {
        dialog.showModal()
        message.textContent = ''
        save.disabled = true
        try {
            const settings = await request('/admin/api/global-settings')
            const status = await request('/api/status')
            fields.chunk.value = settings.chunk
            fields.mtp_depth.value = settings.mtp_depth
            fields.adaptive_mtp.checked = settings.adaptive_mtp
            fields.ane.value = form.dataset.mode = status.ane_mode
            save.disabled = false
        } catch (e) { message.textContent = e.message }
    }
    if (location.hash === '#native') window.openNativeOptions()
})()
