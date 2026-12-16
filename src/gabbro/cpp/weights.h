#pragma once
#include "metal.h"
#include "safetensors.h"
#include "expert_gather.h"
#include "lora.h"
#include <cstring>
#include <future>

struct Weights {
    static A pack_projections(const A& left,const A& right){
        auto shape=left.shape();
        size_t groups=shape.size()==3?shape[0]:1;
        shape[shape.size()-2]+=right.shape(-2);
        size_t a=left.nbytes()/groups,b=right.nbytes()/groups;
        MemoryBudget::current().check("Model load",left.nbytes()+right.nbytes());
        auto storage=mx::allocator::malloc(left.nbytes()+right.nbytes());
        auto dst=static_cast<char*>(storage.buffer().raw_ptr());
        for(size_t i=0;i<groups;i++){
            memcpy(dst,left.data<char>()+i*a,a);
            memcpy(dst+a,right.data<char>()+i*b,b);
            dst+=a+b;
        }
        return A(std::move(storage),shape,left.dtype());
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
    vector<unique_ptr<safetensors::Mapping>> files;
    unordered_map<string,pair<const char*,size_t>> tables;
    vector<int64_t> mult,offsets,sizes;
    struct Table { const char *weights,*scales,*biases; };
    vector<Table> parts;
    vector<size_t> ends;
    // One CPU producer per session. The inference thread waits for the result
    // before consuming a block and before starting another read on this model.
    struct HotRow {
        uint64_t key=UINT64_MAX;
        uint32_t weights[16];
        uint16_t scales[4],biases[4];
    };
    struct Packed {
        vector<uint32_t> w;
        vector<uint16_t> s,b;
        int prev,older,hits=0;
        Packed(int n,int p,int o):w(n*16),s(n*4),b(n*4),prev(p),older(o){}
    };
    mutable vector<HotRow> hot;


    const A& at(const string& name) const {
        auto it=arrays.find(name);
        if(it==arrays.end()) throw runtime_error("Missing tensor "+name);
        return it->second;
    }
    static constexpr auto requirement="Expected Qwen4-35B-A3B-oQ3e-mtp (7 MLX shards)";
    static constexpr auto repository="Qwen4-35B-A3B-oQ3e-mtp";
    static bool supported(J config){
        auto type=get(config,"model_type");
        auto text=get(config,"text_config"),quant=get(config,"quantization");
        return json_object_is_type(type,json_type_string) && str(type)=="qwen4_moe" &&
            num(text,"hidden_size")==2048 && num(text,"num_hidden_layers")==40 &&
            num(text,"num_attention_heads")==16 && num(text,"num_key_value_heads")==2 &&
            num(text,"head_dim")==256 && num(text,"vocab_size")==248320 &&
            num(text,"num_experts")==256 && num(text,"num_experts_per_tok")==8 &&
            num(text,"moe_intermediate_size")==512 && num(text,"split_ngram_parts")==128 &&
            num(text,"mtp_num_hidden_layers")==1 && num(quant,"group_size")==64 &&
            num(quant,"bits")==3 && num(get(quant,"language_model.lm_head"),"bits")==6;
    }
    static string shard(int i){
        return "model-0000"+to_string(i)+"-of-00007.safetensors";
    }
    static bool available(const filesystem::path& dir){
        Json config(json_object_from_file((dir/"config.json").c_str()),json_object_put);
        if(!supported(config.get()) || !filesystem::is_regular_file(dir/"tiktoken.model") ||
           !filesystem::is_regular_file(dir/"tokenizer_config.json")) return false;
        for(int i=1;i<=7;i++) if(!filesystem::is_regular_file(dir/shard(i))) return false;
        return true;
    }
    static constexpr int max_context=65536;
    static int context_limit(J config){
        auto text=get(config,"text_config");
        int native=num(text?text:config,"max_position_embeddings");
        return native>0?min(native,max_context):16384;
    }
    int context=16384;
    static constexpr int width=2048,end_id=248046,stop_id=248044;
    string head="language_model.lm_head";
    unordered_map<string,pair<A,A>> adapters;

    static A adapter_matrix(const A& source,bool transpose,optional<float> scale={}){
        if(!scale && !transpose) return source;
        auto shape=source.shape();
        if(transpose) swap(shape[0],shape[1]);
        auto dtype=scale?mx::float32:source.dtype();
        auto storage=mx::allocator::malloc(source.size()*dtype.size());
        auto read=[&](auto input){
            using T=remove_cv_t<remove_pointer_t<decltype(input)>>;
            auto raw=storage.buffer().raw_ptr();
            for(size_t i=0;i<source.size();i++){
                size_t j=transpose?(i%shape[0])*shape[1]+i/shape[0]:i;
                if(scale) static_cast<float*>(raw)[j]=float(input[i]) * *scale;
                else static_cast<T*>(raw)[j]=input[i];
            }
        };
        switch(source.dtype()){
            case mx::float16:read(source.data<_Float16>());break;
            case mx::bfloat16:read(source.data<mx::bfloat16_t>());break;
            case mx::float32:read(source.data<float>());break;
            case mx::float64:read(source.data<double>());break;
            case mx::int8:read(source.data<int8_t>());break;
            case mx::int16:read(source.data<int16_t>());break;
            case mx::int32:read(source.data<int32_t>());break;
            case mx::int64:read(source.data<int64_t>());break;
            case mx::bool_:
            case mx::uint8:read(source.data<uint8_t>());break;
            case mx::uint16:read(source.data<uint16_t>());break;
            case mx::uint32:read(source.data<uint32_t>());break;
            case mx::uint64:read(source.data<uint64_t>());break;
            default:throw invalid_argument("Invalid adapter type");
        }
        return A(std::move(storage),shape,dtype);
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
        auto tensors=safetensors::Reader(path+(peft?"/adapter_model.safetensors":"/adapters.safetensors")).load();
        string left=peft?".lora_A.weight":".lora_a",right=peft?".lora_B.weight":".lora_b";
        for(auto& [key,a]:tensors){
            if(!key.ends_with(left)) continue;
            string name=key.substr(0,key.size()-left.size());
            if(!tensors.contains(name+right)) throw invalid_argument("Missing LoRA B");
            auto b=tensors.at(name+right);
            if(name.starts_with("base_model.model.")) name.erase(0,17);
            if(name.starts_with("model.")) name="language_model."+name;
            if(!arrays.contains(name+".weight") || name.ends_with("embed_tokens") || name.starts_with("mtp.") ||
               name.find(".switch_mlp.")!=string::npos) throw invalid_argument("Unsupported adapter target "+name);
            auto& base=at(name+".weight");
            if(base.ndim()!=2 || a.ndim()!=2 || b.ndim()!=2) throw invalid_argument("Expected linear adapter");
            int input=base.shape(1);
            if(formats.contains(name)) input=at(name+".scales").shape(1)*formats.at(name).first;
            int rank=a.shape(peft?0:1);
            if(rank<=0 || a.shape(peft?1:0)!=input || b.shape(peft?1:0)!=rank || b.shape(peft?0:1)!=base.shape(0))
                throw invalid_argument("Adapter dimensions do not match "+name);
            auto scale=peft?json_object_get_double(get(cfg,"lora_alpha"))/rank:
                json_object_get_double(get(get(cfg,"lora_parameters"),"scale"));
            if(!isfinite(scale) || !scale) throw invalid_argument("Invalid LoRA scale");
            adapters.emplace(name,make_pair(adapter_matrix(a,peft),adapter_matrix(b,peft,float(scale))));
        }
        if(adapters.empty() || adapters.size()*2!=tensors.size()) throw invalid_argument("Incomplete LoRA tensor pairs");
    }

    explicit Weights(const string& path) {
        auto config=own(json_object_from_file((path+"/config.json").c_str()));
        if(!supported(config.get())) throw invalid_argument(requirement);
        context=context_limit(config.get());
        auto quant=get(config.get(),"quantization");
        hot.resize(131072);
        mx::set_cache_limit(1024ULL*1024*1024);
        for(int i=1;i<=7;i++){
            string file=path+"/"+shard(i);
            safetensors::Reader shard(file);
            const char* mapping=nullptr;
            for(auto& tensor:shard.tensors){
                auto& stored=tensor.name;
                if(stored.starts_with(ple+"ngram_embedding.shards.")){
                    if(!mapping) mapping=files.emplace_back(make_unique<safetensors::Mapping>(shard.file.fd,shard.size))->data;
                    if(!tables.emplace(stored,make_pair(mapping+tensor.offset,tensor.bytes)).second)
                        throw runtime_error("Duplicate PLE tensor");
                    continue;
                }
                auto key=tensor_name(stored);
                if((!key.starts_with("vision_tower.") && !key.starts_with("language_model.") && !key.starts_with("mtp.")) || key.find(".shards.")!=string::npos ||
                   key.find(".mtp.")!=string::npos) continue;
                auto v=shard.read(tensor,true);
                if(key.ends_with(".linear_attn.conv1d.weight") && v.shape()!=mx::Shape{8192,4,1})
                    throw runtime_error("Unexpected GDN convolution layout");
                if(key.ends_with(".linear_attn.norm.weight") && v.size()!=128)
                    throw runtime_error("Unexpected GDN normalization layout");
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
            }
            MemoryBudget::current().check("Model load");
            cerr<<"Loaded shard "<<i<<"/7\n";
        }
        // Store Gate/Up contiguously, releasing the original tensors per layer.
        for(int i=0;i<41;i++){
            string mlp=(i==40?"mtp.layers.0.":root+"layers."+to_string(i)+".")+"mlp.";
            auto validate=[&](const string& name,int k,int n,int group,int bits,bool routed){
                auto& w=at(name+".weight");
                auto& s=at(name+".scales");
                auto& b=at(name+".biases");
                mx::Shape weights{n,k*bits/32},scales{n,k/group};
                if(routed){
                    weights.insert(weights.begin(),256);
                    scales.insert(scales.begin(),256);
                }
                if(formats.at(name)!=pair{group,bits} || w.dtype()!=mx::uint32 ||
                   s.dtype()!=mx::float16 || b.dtype()!=mx::float16 ||
                   w.shape()!=weights || s.shape()!=scales || b.shape()!=scales)
                    throw runtime_error("Unexpected projection layout "+name);
            };
            auto& router=at(mlp+"gate.weight");
            if(router.shape()!=mx::Shape{256,2048} || router.dtype()!=mx::float16)
                throw runtime_error("Unexpected router layout "+mlp);
            auto p=mlp+"switch_mlp.";
            auto gate=p+"gate_proj",up=p+"up_proj",both=p+"gate_up";
            int bits=i==40?4:3;
            validate(gate,2048,512,64,bits,true);
            validate(up,2048,512,64,bits,true);
            validate(p+"down_proj",512,2048,64,bits,true);
            validate(mlp+"shared_expert.gate_proj",2048,512,128,8,false);
            validate(mlp+"shared_expert.up_proj",2048,512,128,8,false);
            validate(mlp+"shared_expert.down_proj",512,2048,128,8,false);
            validate(mlp+"shared_expert_gate",2048,1,64,8,false);
            for(string suffix:{".weight",".scales",".biases"}){
                auto packed=pack_projections(at(gate+suffix),at(up+suffix));
                arrays.emplace(both+suffix,packed);
                arrays.erase(gate+suffix);
                arrays.erase(up+suffix);
            }
            formats.emplace(both,formats.at(gate));
        }
        // The HC kernels index packed rows directly, including the final mixer.
        auto validate_hc=[&](const string& p,bool inject){
            auto projection=[&](const string& name,int width,int outputs){
                auto key=p+name;
                auto [group,bits]=formats.at(key);
                auto& weight=at(key+".weight");
                auto& scales=at(key+".scales");
                auto& biases=at(key+".biases");
                if(group!=64 || (bits!=4 && bits!=5 && bits!=6) ||
                   weight.dtype()!=mx::uint32 || weight.shape()!=mx::Shape{outputs,width*bits/32} ||
                   scales.dtype()!=mx::float16 || biases.dtype()!=mx::float16 ||
                   scales.shape()!=mx::Shape{outputs,width/group} || biases.shape()!=scales.shape())
                    throw runtime_error("Unexpected HC projection layout "+key);
            };
            auto& norm=at(p+"hc_norm.weight");
            if(norm.size()!=8192 || norm.dtype()!=mx::float16)
                throw runtime_error("Unexpected HC norm layout "+p);
            projection("input_mix_weight_down",8192,256);
            projection("input_mix_weight_up",256,8192);
            if(inject) projection("block_inject_weight",8192,4);
        };
        validate_hc(root+"hyper_connection_mixer.",false);
        validate_hc("mtp.hyper_connection_mixer.",false);
        for(string side:{"attn","mlp"}) validate_hc("mtp.layers.0."+side+"_hyper_connection.",true);
        auto draft_affine=[&](const string& name,int k,int n,int bits){
            auto& w=at(name+".weight");
            auto& s=at(name+".scales");
            auto& b=at(name+".biases");
            if(formats.at(name)!=pair{64,bits} || w.dtype()!=mx::uint32 ||
               w.shape()!=mx::Shape{n,k*bits/32} || s.shape()!=mx::Shape{n,k/64} ||
               b.shape()!=s.shape() || s.dtype()!=mx::float16 || b.dtype()!=mx::float16)
                throw runtime_error("Unexpected draft affine layout "+name);
        };
        draft_affine(head,2048,248320,6);
        draft_affine("mtp.fc_hidden",2048,2048,4);
        draft_affine("mtp.fc_embedding",2048,2048,4);
        string attn="mtp.layers.0.self_attn.";
        draft_affine(attn+"q_proj",2048,8192,4);
        draft_affine(attn+"o_proj",4096,2048,4);
        draft_affine(attn+"k_proj",2048,512,4);
        draft_affine(attn+"v_proj",2048,512,4);
        draft_affine(attn+"indexer.index_qk_proj",2048,640,4);
        if(at("mtp.pre_fc_norm_embedding.weight").size()!=2048 ||
           at("mtp.pre_fc_norm_hidden.weight").size()!=8192)
            throw runtime_error("Unexpected draft normalization layout");
        // A shared affine layout allows one projection without requantizing.
        // Keep the original views for independently adapted LoRA branches.
        for(int i=0;i<40;i++) for(string side:{"attn","mlp"}){
            auto p=root+"layers."+to_string(i)+"."+side+"_hyper_connection.";
            validate_hc(p,true);
            auto down=p+"input_mix_weight_down",inject=p+"block_inject_weight",both=p+"packed_hc";
            if(!formats.contains(down) || !formats.contains(inject) || formats.at(down)!=formats.at(inject)) continue;
            auto [group,bits]=formats.at(down);
            if(group!=64 || (bits!=5 && bits!=6)) continue;
            for(string suffix:{".weight",".scales",".biases"}){
                auto& d=arrays.at(down+suffix);
                auto& j=arrays.at(inject+suffix);
                auto packed=pack_projections(d,j);
                d.copy_shared_buffer(packed,d.strides(),d.flags(),d.size());
                j.copy_shared_buffer(packed,j.strides(),j.flags(),j.size(),d.size());
                arrays.emplace(both+suffix,packed);
            }
            formats.emplace(both,formats.at(down));
        }
        // Keep constant FP32 operations outside the per-token replay graph.
        for(auto& [key,v]:arrays){
            bool norm=key.ends_with(".weight") && key.find("norm")!=string::npos &&
                      !key.starts_with("vision_tower.") && v.size()<=8192 &&
                      (v.dtype()==mx::float16 || v.dtype()==mx::float32);
            if(!norm) continue;
            auto storage=mx::allocator::malloc(v.size()*sizeof(float));
            auto dst=static_cast<float*>(storage.buffer().raw_ptr());
            auto shift=[&](auto src){
                for(size_t i=0;i<v.size();i++) dst[i]=float(src[i])+1.f;
            };
            if(v.dtype()==mx::float16) shift(v.data<__fp16>());
            else shift(v.data<float>());
            prepared.emplace(key,A(std::move(storage),v.shape(),mx::float32));
        }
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
            parts.push_back({tables.at(base+".weight").first,tables.at(base+".scales").first,
                             tables.at(base+".biases").first});
            ends.push_back(end+=n);
        }
        tables.clear();
        for(int i=0;i<16;i++) if(sizes[i]<=0 || offsets[i]<0 ||
            uint64_t(offsets[i])+sizes[i]>end) throw runtime_error("Invalid PLE dimensions");
    }
    A linear(const string& p,const A& x,bool verifying=false) const {
        auto y=base_linear(p,x,verifying);
        if(!adapters.empty()){
            if(auto it=adapters.find(p);it!=adapters.end()){
                auto& [a,b]=it->second;
                int width=x.shape(-1);
                if(x.ndim()==2 && width>=256 && width<=8192 && has_single_bit(unsigned(width)) &&
                   x.shape(0)<=2048 && x.dtype()==mx::float16 &&
                   y.dtype()==mx::float16 && a.shape(1)%4==0 && a.shape(1)<=128 && b.shape(1)>=256 &&
                   (a.dtype()==mx::float16 || a.dtype()==mx::bfloat16 || a.dtype()==mx::float32))
                    return native::lora(mx::contiguous(x),a,b,y);
                y=y+mx::astype(mx::matmul(mx::matmul(x,a),b),y.dtype());
            }
        }
        return y;
    }
    A base_linear(const string& p,const A& x,bool verifying) const {
        auto& w=at(p+".weight");
        // Batched matrix-vector products keep the one-token reduction order.
        auto batch=[n=x.shape(0)](const A& t){
            return mx::broadcast_to(t,{n,t.shape(0),t.shape(1)});
        };
        if(w.dtype()!=mx::uint32){
            if(p.starts_with("vision_tower.") && x.ndim()==2 && w.ndim()==2 &&
               x.dtype()==mx::float16 && w.dtype()==mx::float16 && x.shape(1)==w.shape(1) &&
               w.shape(0)%16==0 && w.shape(1)%16==0 && w.shape(1)>=32)
                return native::dense_projection(mx::contiguous(x),w);
            auto wt=mx::transpose(w);
            if(verifying) return mx::squeeze(mx::matmul(mx::expand_dims(x,1),batch(wt)),1);
            return mx::matmul(x,wt);
        }
        auto [gs,bits]=formats.at(p);
        auto& s=at(p+".scales");
        auto& b=at(p+".biases");
        if((!verifying || x.shape(0)<=4) && (p.starts_with(root) || p.starts_with("mtp.") || p==head) &&
           (gs==64 || gs==128) && (bits==4 || bits==5 || bits==6 || bits==8))
            return native::prompt_gemm(x,w,s,b,gs,bits,verifying);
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
        const auto& tokens=ordered?layout[1]:idx;
        vector<A> blocks;
        if(n>=128) blocks=route_blocks(experts);
        auto project=[&](const string& name,const A& activation){
            auto& w=at(name+".weight");
            auto& s=at(name+".scales");
            auto& b=at(name+".biases");
            // The grouped MMA rounds dequantized weights to half. Below 128
            // tokens MLX 0.32.5 instead applies the scale to the FP32 dot.
            if(n<128) return native::expert_rows(activation,experts,tokens,w,s,b,formats.at(name).second);
            return native::expert_matrix(activation,tokens,blocks,w,s,b,formats.at(name).second);
        };
        auto pair=project(p+"gate_up",x);
        auto out=project(p+"down_proj",native::expert_swiglu(pair));
        return ordered?combine_routes<true>(out,scores,layout):combine_routes<false>(out,scores,layout);
    }
    A embed(const A& idx) const {
        auto p=root+"embed_tokens";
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
                auto& slot=hot[(uint64_t(index)*0x9e3779b97f4a7c15ULL)>>47];
                if(slot.key!=index){
                    auto part=upper_bound(ends.begin(),ends.end(),index)-ends.begin();
                    auto row=index-(part?ends[part-1]:0);
                    auto& table=parts[part];
                    memcpy(slot.weights,table.weights+64*row,64);
                    memcpy(slot.scales,table.scales+8*row,8);
                    memcpy(slot.biases,table.biases+8*row,8);
                    slot.key=index;
                }else packed.hits++;
                memcpy(packed.w.data()+16*r,slot.weights,64);
                memcpy(packed.s.data()+4*r,slot.scales,8);
                memcpy(packed.b.data()+4*r,slot.biases,8);
            }
            older=id==248044?248044:prev;
            prev=id;
        }
        packed.prev=prev;packed.older=older;
        return packed;
    }

};
