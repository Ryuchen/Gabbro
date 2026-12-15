const fs = require('node:fs')
const path = require('node:path')
const nj = require('nunjucks')
const source = path.resolve(__dirname, '../../../web')
const checkOnly = process.argv[2] === '--check'
const dest = checkOnly ? null : path.resolve(process.argv[2])
const version = fs.readFileSync(path.resolve(__dirname,'../cpp/version.h'),'utf8').match(/native_version\[\] = "([^"]+)"/)[1]
const json = x => JSON.stringify(x).replaceAll('<','\\u003c')
const locale = lang => JSON.parse(fs.readFileSync(path.join(source,'i18n',lang+'.json'),'utf8'))

// Jinja pairs in lists must be arrays in Nunjucks.
function pairs(tag) {
    let list=0, last='', stack=[]
    return tag.replace(/,\s*]/g,']').replace(/"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s]/g,token=>{
        let result=token
        if(token==='[')list++
        if(token===']')list--
        if(token==='('){
            const pair=list>0 && (last==='[' || last===',')
            stack.push(pair)
            if(pair) result='['
        }
        if(token===')' && stack.pop())result=']'
        last=token
        return result
    })
}
class Templates extends nj.FileSystemLoader {
    getSource(name){
        const tpl=super.getSource(name)
        tpl.src=tpl.src.replace(/\{[%{][\s\S]*?(?:%\}|\}\})/g, pairs)
        if(name.endsWith('_recommendations.html')){
            tpl.src=tpl.src.replace("'oQ' + {{ item }}.level + 'e'", "{{ item }}.quant_label || ('oQ' + {{ item }}.level + 'e')")
        }
        if(name==='dashboard.html'){
            tpl.src=tpl.src.replace(/(<script src=.*js\/dashboard\.js.*<\/script>)/,
                '$1\n<script src="{{ static(\'js/native.js\') }}"></script>')
        }
        if(name.endsWith('_engine_versions.html')){
            tpl.src=tpl.src.replace('<code class=', '<code :role="key === \'native\' ? \'button\' : null" '+
                ':tabindex="key === \'native\' ? 0 : null" :title="key === \'native\' ? \'M1 Max · MTP · ANE\' : null" '+
                ':class="{\'cursor-pointer\':key === \'native\'}" @click="key === \'native\' && openNativeOptions()" '+
                '@keydown.enter.prevent="key === \'native\' && openNativeOptions()" class=')
        }
        if(name==='chat.html'){
            // Use the same HttpOnly session as the dashboard, never serialize the key.
            tpl.src=tpl.src.replace(/const serverApiKey = [\s\S]*?if \(storedKey\) \{/, '{')
                .replace("return localStorage.getItem(API_KEY_STORAGE_KEY) || '';", "return '';")
                .replace('localStorage.setItem(API_KEY_STORAGE_KEY, this.apiKeyInput.trim());',
                    "location.assign('/admin'); return;")
                .replace('localStorage.removeItem(API_KEY_STORAGE_KEY);', "location.assign('/admin');")
            if(tpl.src.includes('const serverApiKey =')) throw Error('Unexpected chat credential template')
        }
        return tpl
    }
}
if (!checkOnly) {
    fs.mkdirSync(dest,{recursive:true})
    fs.cpSync(path.join(source,'static'),path.join(dest,'static'),{recursive:true})
    fs.copyFileSync(path.join(__dirname,'native.js'),path.join(dest,'static/js/native.js'))
    const evaluations=path.resolve(source,'../data/eval')
    const data=path.join(dest,'../eval-data')
    fs.mkdirSync(data,{recursive:true})
    for(const name of fs.readdirSync(path.join(evaluations,'data'))){
        if(name.endsWith('.jsonl'))
            fs.copyFileSync(path.join(evaluations,'data',name),path.join(data,name))
    }
}
const english=locale('en')
async function main(){
let pages=0
for(const file of fs.readdirSync(path.join(source,'i18n')).filter(f=>f.endsWith('.json'))){
    const lang=file.slice(0,-5), words={...english,...locale(lang)}
    const env=new nj.Environment(new Templates(path.join(source,'templates')),{autoescape:true})
    env.addGlobal('t',key=>words[key]??key)
    env.addGlobal('static',key=>'/admin/static/'+key+'?v='+version)
    env.addFilter('tojson',value=>new nj.runtime.SafeString(json(value)))
    env.addFilter('forceescape',v=>new nj.runtime.SafeString(nj.lib.escape(String(v))))
    for(const page of ['login','dashboard','chat']){
        const html=await new Promise((ok,fail)=>env.render(page+'.html',{api_key_configured:true,custom_theme:()=>null,
            version,current_lang:lang,locale_json:json(words)},(err,result)=>err?fail(err):ok(result)))
        if(page==='dashboard' && !['panel-status','js/native.js','openNativeOptions'].every(s=>html.includes(s)))
            throw Error('Missing dashboard templates or native bindings')
        if(/\/(?:admin\/)?api\/(?:cluster|prefill-helper|transformers-runtime|update-check)\b|js\/cluster\.js/.test(html))
            throw Error('Retired service referenced by '+page+' in '+lang)
        const name=page+'.'+lang+'.html'
        if(checkOnly){
            for(const [,attrs,script] of html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/gi)){
                if(script.trim() && !/json|module/.test(attrs)) new (require('node:vm').Script)(script,{filename:name})
            }
            pages++
        }else fs.writeFileSync(path.join(dest,name),html)
    }
}
if(checkOnly) console.log('PASS rendered and checked '+pages+' localized pages in memory')
}
main()
