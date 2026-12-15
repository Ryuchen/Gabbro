#pragma once
#include "metal.h"
#include <future>

struct Mapping {
    const char* data;
    size_t size;
    explicit Mapping(const string& path) {
        int fd=open(path.c_str(),O_RDONLY);
        struct stat st{};
        if(fd<0) throw runtime_error("Cannot open "+path);
        if(fstat(fd,&st) || st.st_size<8) {
            close(fd);
            throw runtime_error("Invalid shard "+path);
        }
        size=st.st_size;
        data=static_cast<const char*>(mmap(nullptr,size,PROT_READ,MAP_PRIVATE,fd,0));
        close(fd);
        if(data==MAP_FAILED) throw runtime_error("Cannot map "+path);
    }
    ~Mapping(){ munmap(const_cast<char*>(data),size); }
    Mapping(const Mapping&)=delete;
};
struct Weights {
    static void check_memory(const char* stage){
        if(server_options.guard && mx::get_active_memory()>=server_options.guard)
            throw invalid_argument(string(stage)+" memory guard exceeded");
    }
    static string tensor_name(const string& key){
        for(string_view prefix:{"language_model.model.","model.language_model.","language_model.","model."}){
            if(key.starts_with(prefix) && string_view(key).substr(prefix.size()).starts_with("mtp."))
                return key.substr(prefix.size());
        }
        return key;
    }
    string root="language_model.model.";
    const string ple=root+"layers.1.ple.ple_embedding.";
    unordered_map<string,A> arrays,prepared;
    unordered_map<string,pair<int,int>> formats;
    vector<unique_ptr<Mapping>> files;
    unordered_map<string,pair<const char*,size_t>> tables;
    vector<int64_t> mult,offsets,sizes;
    struct PleTables {
        A weights,scales,biases;
        explicit PleTables(int n):
            weights(mx::allocator::malloc(size_t(n)*64),{n,16},mx::uint32),
            scales(mx::allocator::malloc(size_t(n)*8),{n,4},mx::uint16),
            biases(mx::allocator::malloc(size_t(n)*8),{n,4},mx::uint16){}
        size_t bytes() const { return weights.nbytes()+scales.nbytes()+biases.nbytes(); }
    };
    optional<PleTables> resident;
    struct Packed {
        vector<uint32_t> w;
        vector<uint16_t> s,b;
        int prev,older,hits=0;
        Packed(int n,int p,int o):w(n*16),s(n*4),b(n*4),prev(p),older(o){}
    };


    const A& at(const string& name) const {
        auto it=arrays.find(name);
        if(it==arrays.end()) throw runtime_error("Missing tensor "+name);
        return it->second;
    }
    void map_tables(const string& path) {
        auto& f=*files.emplace_back(make_unique<Mapping>(path));
        uint64_t len;
        memcpy(&len,f.data,8);
        if(len>f.size-8 || len>64000000) throw runtime_error("Invalid safetensors header");
        auto header=own(json_tokener_parse(string(f.data+8,len).c_str()));
        json_object_object_foreach(header.get(), key, info) {
            string k=key;
            if(!k.starts_with(ple+"ngram_embedding.shards.")) continue;
            J pos=get(info,"data_offsets");
            size_t lo=json_object_get_uint64(json_object_array_get_idx(pos,0));
            size_t hi=json_object_get_uint64(json_object_array_get_idx(pos,1));
            if(hi<lo || hi>f.size-8-len) throw runtime_error("Invalid table offset");
            if(!tables.emplace(k,make_pair(f.data+8+len+lo,hi-lo)).second)
                throw runtime_error("Duplicate PLE tensor");
        }
    }
    static constexpr int max_context=65536;
    static int context_limit(J config){
        auto text=get(config,"text_config");
        int native=num(text?text:config,"max_position_embeddings");
        int limit=get(config,"model_type") && str(get(config,"model_type")).starts_with("qwen4")?max_context:16384;
        return native>0?min(native,limit):16384;
    }
    int context=16384;
    bool dense=false;
    int width=2048,heads=0,kv_heads=0,head_dim=0,blocks=0,end_id=248046,stop_id=248044;
    float epsilon=0,theta=0;
    string head="language_model.lm_head";
    unordered_map<string,pair<A,A>> adapters;

    void load_dense(const string& path,J cfg){
        dense=true;
        root="model.";
        width=num(cfg,"hidden_size");
        heads=num(cfg,"num_attention_heads");
        kv_heads=num(cfg,"num_key_value_heads");
        blocks=num(cfg,"num_hidden_layers");
        if(width<=0 || heads<=0 || kv_heads<=0 || heads%kv_heads || blocks<=0 || blocks>256 ||
           get(cfg,"rope_scaling") || json_object_get_boolean(get(cfg,"use_sliding_window")))
            throw invalid_argument("Unsupported dense architecture");
        head_dim=get(cfg,"head_dim")?num(cfg,"head_dim"):width/heads;
        theta=json_object_get_double(get(cfg,"rope_theta"));
        epsilon=json_object_get_double(get(cfg,"rms_norm_eps"));
        end_id=num(cfg,"eos_token_id");stop_id=num(cfg,"bos_token_id");
        if(head_dim<=0 || theta<=0 || epsilon<=0 || !end_id) throw invalid_argument("Invalid attention configuration");
        auto quant=get(cfg,"quantization");
        for(auto& f:filesystem::directory_iterator(path)){
            auto name=f.path().filename().string();
            if(!f.is_regular_file() || !(name=="model.safetensors" ||
               (name.starts_with("model-") && name.ends_with(".safetensors")))) continue;
            auto shard=mx::load_safetensors(f.path().string());
            vector<A> values;
            for(auto& [key,v]:shard.first){
                if(key.ends_with(".scales")){
                    string prefix=key.substr(0,key.size()-7);
                    auto q=get(quant,prefix);
                    if(!q) q=quant;
                    if(!q || (get(q,"mode") && str(get(q,"mode"))!="affine") ||
                       num(q,"bits")<2 || num(q,"bits")>8 || num(q,"group_size")<=0)
                        throw invalid_argument("Unsupported dense quantization");
                    formats.emplace(prefix,make_pair(num(q,"group_size"),num(q,"bits")));
                }
                if(!arrays.emplace(key,v).second) throw invalid_argument("Duplicate tensor");
                values.push_back(v);
            }
            if(!values.empty()) mx::eval(values);
            check_memory("Model load");
        }
        head=arrays.contains("lm_head.weight")?"lm_head":"model.embed_tokens";
        if(at("model.embed_tokens.weight").shape(0)!=num(cfg,"vocab_size") ||
           at("model.norm.weight").size()!=size_t(width)) throw invalid_argument("Invalid dense dimensions");
        for(int i=0;i<blocks;i++){
            string p="model.layers."+to_string(i)+".";
            for(auto name:{"self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj",
                           "mlp.up_proj","mlp.gate_proj","mlp.down_proj"}) at(p+name+".weight");
        }
    }

    void apply_adapter(const string& path){
        if(path.empty()) return;
        auto config=own(json_object_from_file((path+"/adapter_config.json").c_str()));
        J cfg=config.get();
        bool peft=get(cfg,"peft_type");
        if(peft){
            if(str(get(cfg,"peft_type"))!="LORA" || (get(cfg,"bias") && str(get(cfg,"bias"))!="none"))
                throw invalid_argument("Expected plain LoRA");
            for(auto field:{"use_dora","use_rslora","fan_in_fan_out","lora_bias"})
                if(json_object_get_boolean(get(cfg,field))) throw invalid_argument("Unsupported LoRA variant");
            for(auto field:{"alpha_pattern","rank_pattern","modules_to_save"})
                if(get(cfg,field) && string(json_object_to_json_string_ext(get(cfg,field),JSON_C_TO_STRING_PLAIN))!="{}" && string(json_object_to_json_string_ext(get(cfg,field),JSON_C_TO_STRING_PLAIN))!="[]")
                    throw invalid_argument("Per-layer LoRA options unsupported");
        }else if(get(cfg,"fine_tune_type") && str(get(cfg,"fine_tune_type"))!="lora")
            throw invalid_argument("Unsupported adapter type");
        auto tensors=mx::load_safetensors(path+(peft?"/adapter_model.safetensors":"/adapters.safetensors")).first;
        string left=peft?".lora_A.weight":".lora_a",right=peft?".lora_B.weight":".lora_b";
        for(auto& [key,a]:tensors){
            if(!key.ends_with(left)) continue;
            string name=key.substr(0,key.size()-left.size());
            if(!tensors.contains(name+right)) throw invalid_argument("Missing LoRA B");
            auto b=tensors.at(name+right);
            if(name.starts_with("base_model.model.")) name.erase(0,17);
            if(!dense && name.starts_with("model.")) name="language_model."+name;
            if(!arrays.contains(name+".weight") || name.ends_with("embed_tokens") || name.starts_with("mtp.") ||
               name.find(".switch_mlp.")!=string::npos) throw invalid_argument("Unsupported adapter target "+name);
            auto& base=at(name+".weight");
            if(base.ndim()!=2 || a.ndim()!=2 || b.ndim()!=2) throw invalid_argument("Expected linear adapter");
            int input=base.shape(1);
            if(formats.contains(name)) input=at(name+".scales").shape(1)*formats.at(name).first;
            A x=peft?mx::transpose(a):a,y=peft?mx::transpose(b):b;
            int rank=x.shape(1);
            if(rank<=0 || x.shape(0)!=input || y.shape(0)!=rank || y.shape(1)!=base.shape(0))
                throw invalid_argument("Adapter dimensions do not match "+name);
            auto scale=peft?json_object_get_double(get(cfg,"lora_alpha"))/rank:
                json_object_get_double(get(get(cfg,"lora_parameters"),"scale"));
            if(!isfinite(scale) || !scale) throw invalid_argument("Invalid LoRA scale");
            x=mx::contiguous(x);
            y=mx::contiguous(y*A(float(scale)));
            mx::eval(x,y);
            adapters.emplace(name,make_pair(x,y));
        }
        if(adapters.empty() || adapters.size()*2!=tensors.size()) throw invalid_argument("Incomplete LoRA tensor pairs");
    }

    explicit Weights(const string& path) {
        auto config=own(json_object_from_file((path+"/config.json").c_str()));
        context=context_limit(config.get());
        auto type=get(config.get(),"model_type");
        if(type && (str(type)=="qwen2" || str(type)=="qwen3")){
            load_dense(path,config.get());
            return;
        }
        auto text=get(config.get(),"text_config"), quant=get(config.get(),"quantization");
        if(num(text,"hidden_size")!=2048 || num(text,"num_hidden_layers")!=40 ||
           num(text,"vocab_size")!=248320 || num(text,"split_ngram_parts")!=128 || !quant)
            throw runtime_error("Expected Qwen4-35B-A3B-oQ3e-mtp");
        if(num(get(quant,"language_model.lm_head"),"bits")!=6 ||
           num(quant,"group_size")!=64 || num(quant,"bits")!=3)
            throw runtime_error("Unsupported output projection or quantization");
        mx::set_cache_limit(1024ULL*1024*1024);
        for(int i=1;i<=7;i++){
            string file=path+"/model-0000"+to_string(i)+"-of-00007.safetensors";
            map_tables(file);
            auto shard=mx::load_safetensors(file);
            vector<A> batch;
            for(auto& [stored,v]:shard.first){
                auto key=tensor_name(stored);
                if((!key.starts_with("vision_tower.") && !key.starts_with("language_model.") && !key.starts_with("mtp.")) || key.find(".shards.")!=string::npos ||
                   key.find(".mtp.")!=string::npos) continue;
                if(key.ends_with(".linear_attn.conv1d.weight") && v.shape()!=mx::Shape{8192,4,1})
                    throw runtime_error("Unexpected GDN convolution layout");
                if(key.ends_with(".linear_attn.norm.weight") && v.size()!=128)
                    throw runtime_error("Unexpected GDN normalization layout");
                if(v.dtype()==mx::bfloat16) v=fp16(v);
                if(key.ends_with(".scales")){
                    string prefix=key.substr(0,key.size()-7);
                    J q=get(quant,stored.substr(0,stored.size()-7));
                    if(!q && stored!=key) q=get(quant,prefix);
                    if(!q) q=quant;
                    if(num(q,"bits")<2 || num(q,"group_size")<1 ||
                       str(get(q,"mode"))!="affine") throw runtime_error("Invalid affine quantization");

                    formats.emplace(prefix,make_pair(num(q,"group_size"),num(q,"bits")));
                }
                if(!arrays.emplace(key,v).second) throw runtime_error("Duplicate tensor: "+key);
                batch.push_back(v);
                if(batch.size()==48){
                    mx::eval(batch);
                    check_memory("Model load");
                    batch.clear();
                }
            }
            if(!batch.empty()) mx::eval(batch);
            check_memory("Model load");
            cerr<<"Loaded shard "<<i<<"/7\n";
        }
        // Store Gate/Up contiguously, releasing the original tensors per layer.
        for(int i=0;i<41;i++){
            string p=(i==40?"mtp.layers.0.":root+"layers."+to_string(i)+".")+"mlp.switch_mlp.";
            auto gate=p+"gate_proj",up=p+"up_proj",both=p+"gate_up";
            if(formats.at(gate)!=make_pair(64,i==40?4:3) || formats.at(gate)!=formats.at(p+"down_proj") || formats.at(gate)!=formats.at(up))
                throw runtime_error("Unexpected affine MoE weights");
            for(string suffix:{".weight",".scales",".biases"}){
                auto packed=mx::concatenate({at(gate+suffix),at(up+suffix)},1);
                mx::eval(packed);
                arrays.emplace(both+suffix,packed);
                arrays.erase(gate+suffix);
                arrays.erase(up+suffix);
            }
            formats.emplace(both,formats.at(gate));
        }
        // A shared affine layout allows one projection without requantizing.
        // Keep the original views for independently adapted LoRA branches.
        for(int i=0;i<40;i++) for(string side:{"attn","mlp"}){
            auto p=root+"layers."+to_string(i)+"."+side+"_hyper_connection.";
            auto down=p+"input_mix_weight_down",inject=p+"block_inject_weight",both=p+"packed_hc";
            if(!formats.contains(down) || !formats.contains(inject) || formats.at(down)!=formats.at(inject)) continue;
            auto [group,bits]=formats.at(down);
            if(group!=64 || (bits!=5 && bits!=6)) continue;
            for(string suffix:{".weight",".scales",".biases"}){
                auto& d=arrays.at(down+suffix);
                auto& j=arrays.at(inject+suffix);
                auto packed=mx::concatenate({d,j},0);
                mx::eval(packed);
                int split=d.shape(0);
                d=rows(packed,0,split);
                j=rows(packed,split,packed.shape(0));
                arrays.emplace(both+suffix,packed);
            }
            formats.emplace(both,formats.at(down));
        }
        // Keep constant FP32 operations outside the per-token replay graph.
        vector<A> values;
        for(auto& [key,v]:arrays){
            bool norm=key.ends_with(".weight") && key.find("norm")!=string::npos &&
                      !key.starts_with("vision_tower.") && v.size()<=8192 &&
                      (v.dtype()==mx::float16 || v.dtype()==mx::float32);
            if(!norm && !key.ends_with(".A_log")) continue;
            auto value=norm?fp32(v)+A(1.f):-mx::exp(fp32(v));
            prepared.emplace(key,value);
            values.push_back(value);
        }
        mx::eval(values);
        auto read64=[&](string key,int n){
            auto& a=at(ple+key);
            if(a.dtype()!=mx::int64 || a.size()!=size_t(n)) throw runtime_error("Invalid PLE metadata");
            return vector<int64_t>(a.data<int64_t>(),a.data<int64_t>()+n);
        };
        mult=read64("layer_multipliers",3);
        sizes=read64("ngram_heads_vocab_sizes",16);
        offsets=read64("ngram_heads_offsets",16);
        size_t end=0;
        for(int i=0;i<128;i++){
            auto base=ple+"ngram_embedding.shards."+to_string(i);
            size_t n=tables.at(base+".weight").second/64;
            if(!n || tables.at(base+".weight").second!=64*n || n>INT_MAX-end ||
               tables.at(base+".scales").second!=8*n || tables.at(base+".biases").second!=8*n)
                throw runtime_error("Invalid PLE quantization");
            end+=n;
        }
        for(int i=0;i<16;i++) if(sizes[i]<=0 || offsets[i]<0 ||
            uint64_t(offsets[i])+sizes[i]>end) throw runtime_error("Invalid PLE dimensions");
        if(server_options.guard && mx::get_active_memory()+end*80>=server_options.guard)
            throw invalid_argument("PLE memory guard exceeded");
        auto& dst=resident.emplace(int(end));
        size_t row=0;
        for(int i=0;i<128;i++){
            auto base=ple+"ngram_embedding.shards."+to_string(i);
            auto copy=[&](const string& suffix,auto* out){
                auto [data,len]=tables.at(base+suffix);
                memcpy(out,data,len);
            };
            copy(".weight",dst.weights.data<uint32_t>()+16*row);
            copy(".scales",dst.scales.data<uint16_t>()+4*row);
            copy(".biases",dst.biases.data<uint16_t>()+4*row);
            row+=tables.at(base+".weight").second/64;
        }
        tables.clear();
        files.clear();
        check_memory("PLE");
    }
    A linear(const string& p,const A& x,optional<A> experts={},bool verifying=false) const {
        auto y=base_linear(p,x,experts,verifying);
        if(!adapters.empty()){
            if(auto it=adapters.find(p);it!=adapters.end()){
                auto& [a,b]=it->second;
                y=y+mx::astype(mx::matmul(mx::matmul(x,a),b),y.dtype());
            }
        }
        return y;
    }
    A base_linear(const string& p,const A& x,optional<A> experts,bool verifying) const {
        auto& w=at(p+".weight");
        // Batched matrix-vector products keep the one-token reduction order.
        auto batch=[n=x.shape(0)](const A& t){
            return mx::broadcast_to(t,{n,t.shape(0),t.shape(1)});
        };
        if(w.dtype()!=mx::uint32){
            auto wt=mx::transpose(w);
            if(verifying) return mx::squeeze(mx::matmul(mx::expand_dims(x,1),batch(wt)),1);
            return mx::matmul(x,wt);
        }
        auto [gs,bits]=formats.at(p);
        auto& s=at(p+".scales");
        auto& b=at(p+".biases");
        if(experts) return mx::gather_qmm(x,w,s,b,nullopt,experts,true,gs,bits);
        // MLX 0.32.5 changes reduction order on wide 3-4 row projections.
        if(verifying && x.shape(0)>=3){
            auto y=mx::quantized_matmul(mx::expand_dims(x,1),batch(w),batch(s),batch(b),true,gs,bits);
            return mx::squeeze(y,1);
        }
        return mx::quantized_matmul(x,w,s,b,true,gs,bits);
    }
    A routed(const string& p,const A& x,const A& idx,const A& scores) const {
        int n=x.shape(0);
        bool ordered=n>=16;
        auto flat=mx::reshape(idx,{-1});
        auto layout=ordered?route_permutation(flat):vector<A>{};
        auto experts=ordered?layout[0]:idx;
        auto inputs=ordered?mx::expand_dims(mx::take(x,layout[1],0),1):
                            mx::reshape(x,{n,1,1,2048});
        vector<A> blocks;
        if(n>=1024 && formats.at(p+"gate_up").second==3) blocks=route_blocks(experts);
        auto project=[&](const string& name,const A& activation){
            auto& w=at(name+".weight");
            auto& s=at(name+".scales");
            auto& b=at(name+".biases");
            if(!blocks.empty())
                return omlx::quant_matmul::affine_gather_qmm_blocks(
                    mx::contiguous(activation),w,s,b,blocks[0],blocks[1],64,3,31);
            return mx::gather_qmm(activation,w,s,b,nullopt,experts,true,64,formats.at(name).second,"affine",nullopt,ordered);
        };
        auto pair=mx::split(project(p+"gate_up",inputs),2,-1);
        auto out=project(p+"down_proj",silu(pair[0])*pair[1]);
        if(ordered) return combine_routes(out,layout[2],scores);
        return mx::sum(mx::reshape(out,{n,8,2048})*mx::expand_dims(scores,2),1);
    }
    A embed(const vector<int>& ids) const {
        auto p=root+"embed_tokens";
        A idx(ids.begin(),{int(ids.size())},mx::int32);
        if(!formats.contains(p)) return mx::take(at(p+".weight"),idx,0);
        auto [gs,bits]=formats.at(p);
        auto take=[&](string k){return mx::take(at(p+k),idx,0);};
        return mx::dequantize(take(".weight"),take(".scales"),take(".biases"),gs,bits);
    }
    Packed read_rows(const vector<int>& ids,int prev,int older) const {
        Packed packed(int(ids.size())*16,prev,older);

        int r=0;
        for(uint64_t id:ids){
            auto hash=id*mult[0] ^ uint64_t(prev)*mult[1];
            for(int j=0;j<16;j++,r++){
                if(j==8) hash^=uint64_t(older)*mult[2];
                size_t index=offsets[j]+hash%sizes[j];
                memcpy(packed.w.data()+16*r,resident->weights.data<uint32_t>()+16*index,64);
                memcpy(packed.s.data()+4*r,resident->scales.data<uint16_t>()+4*index,8);
                memcpy(packed.b.data()+4*r,resident->biases.data<uint16_t>()+4*index,8);
            }
            older=id==248044?248044:prev;
            prev=id;
        }
        packed.prev=prev;packed.older=older;
        return packed;
    }
    A unpack(Packed& packed) const {
        auto& w=packed.w;
        auto& s=packed.s;
        auto& b=packed.b;
        int n=int(w.size()/16);
        auto bf=[&](auto& v){ return fp16(mx::view(A(v.begin(),{n,4},mx::uint16),mx::bfloat16)); };
        auto values=mx::dequantize(A(w.begin(),{n,16},mx::uint32),bf(s),bf(b),32,4);
        return mx::reshape(values*at(ple+"ngram_embedding.weight_scale"),{-1,2048});
    }
};
