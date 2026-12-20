#pragma once
#include "metal.h"
#include "safetensors.h"
#include "expert_gather.h"
#include "lora.h"
#include <cstring>
#include <future>

struct Weights {
    static A pack_projections(initializer_list<A> parts){
        auto shape=parts.begin()->shape();
        size_t groups=shape.size()==3?shape[0]:1;
        size_t bytes=0;
        shape[shape.size()-2]=0;
        for(auto& part:parts){
            shape[shape.size()-2]+=part.shape(-2);
            bytes+=part.nbytes();
        }
        MemoryBudget::current().check("Model load",bytes);
        auto storage=gbr::allocator::malloc(bytes);
        auto dst=static_cast<char*>(storage.buffer().raw_ptr());
        for(size_t i=0;i<groups;i++) for(auto& part:parts){
            size_t size=part.nbytes()/groups;
            memcpy(dst,part.data<char>()+i*size,size);
            dst+=size;
        }
        return A(std::move(storage),shape,parts.begin()->dtype());
    }

    static string tensor_name(const string& key){
        for(string_view prefix:{"language_model.model.","model.language_model.","language_model.","model."}){
            if(key.starts_with(prefix) && string_view(key).substr(prefix.size()).starts_with("mtp."))
                return key.substr(prefix.size());
        }
        return key;
    }
    struct Block {bool linear,ple,flash;};
    static constexpr int depth=40;
    array<Block,depth> blocks;
    bool gdn8=false;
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
    static constexpr auto requirement="Expected Qwen4-35B-A3B-oQ3e-mtp or Qwen4-35B-A3B-oQ4e-mtp (7 MLX shards)";
    static bool repository(string_view name){
        return name=="Qwen4-35B-A3B-oQ3e-mtp" || name=="Qwen4-35B-A3B-oQ4e-mtp";
    }
    static bool supported(J config){
        auto type=get(config,"model_type");
        auto text=get(config,"text_config"),quant=get(config,"quantization");
        int bits=num(quant,"bits");
        return json_object_is_type(type,json_type_string) && str(type)=="qwen4_moe" &&
            num(text,"hidden_size")==2048 && num(text,"num_hidden_layers")==depth &&
            num(text,"num_attention_heads")==16 && num(text,"num_key_value_heads")==2 &&
            num(text,"head_dim")==256 && num(text,"vocab_size")==248320 &&
            num(text,"num_experts")==256 && num(text,"num_experts_per_tok")==8 &&
            num(text,"moe_intermediate_size")==512 && num(text,"split_ngram_parts")==128 &&
            num(text,"mtp_num_hidden_layers")==1 && num(quant,"group_size")==64 &&
            (bits==3 || bits==4) && json_object_is_type(get(quant,"mode"),json_type_string) &&
            str(get(quant,"mode"))=="affine" &&
            num(get(quant,"language_model.lm_head"),"bits")==6 &&
            num(get(quant,"mtp.fc_hidden"),"bits")==(bits==4?8:4);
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
    static constexpr int max_context=262144;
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
        auto dtype=scale?gbr::float32:source.dtype();
        auto storage=gbr::allocator::malloc(source.size()*dtype.size());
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
            case gbr::float16:read(source.data<_Float16>());break;
            case gbr::bfloat16:read(source.data<gbr::bfloat16_t>());break;
            case gbr::float32:read(source.data<float>());break;
            case gbr::float64:read(source.data<double>());break;
            case gbr::int8:read(source.data<int8_t>());break;
            case gbr::int16:read(source.data<int16_t>());break;
            case gbr::int32:read(source.data<int32_t>());break;
            case gbr::int64:read(source.data<int64_t>());break;
            case gbr::bool_:
            case gbr::uint8:read(source.data<uint8_t>());break;
            case gbr::uint16:read(source.data<uint16_t>());break;
            case gbr::uint32:read(source.data<uint32_t>());break;
            case gbr::uint64:read(source.data<uint64_t>());break;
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
        int routed_bits=num(quant,"bits"),draft_bits=num(get(quant,"mtp.fc_hidden"),"bits");
        hot.resize(131072);
        gbr::set_cache_limit(1024ULL*1024*1024);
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
                if(key.ends_with(".linear_attn.conv1d.weight") && v.shape()!=gbr::Shape{8192,4,1})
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
        gdn8=routed_bits==4;
        // Store Gate/Up contiguously, releasing the original tensors per layer.
        for(int i=0;i<=depth;i++){
            string mlp=(i==depth?"mtp.layers.0.":root+"layers."+to_string(i)+".")+"mlp.";
            auto validate=[&](const string& name,int k,int n,int group,int bits,bool routed){
                auto& w=at(name+".weight");
                auto& s=at(name+".scales");
                auto& b=at(name+".biases");
                gbr::Shape weights{n,k*bits/32},scales{n,k/group};
                if(routed){
                    weights.insert(weights.begin(),256);
                    scales.insert(scales.begin(),256);
                }
                if(formats.at(name)!=pair{group,bits} || w.dtype()!=gbr::uint32 ||
                   s.dtype()!=gbr::float16 || b.dtype()!=gbr::float16 ||
                   w.shape()!=weights || s.shape()!=scales || b.shape()!=scales)
                    throw runtime_error("Unexpected projection layout "+name);
            };
            auto layout=[&](unsigned layer_id){
                auto layer=root+"layers."+to_string(layer_id)+".";
                auto affine=[&](const string& key,int input,int output){
                    auto [group,bits]=formats.at(key);
                    validate(key,input,output,group,bits,false);
                };
                auto gdn_layout=[&](int input,int qkv,int z,int gates,bool ple){
                    auto prefix=layer+"linear_attn.";
                    auto check=[&](const string& name,int width){
                        auto key=prefix+"in_proj_"+name;
                        if(gdn8) validate(key,input,width,64,8,false);
                        else affine(key,input,width);
                    };
                    check("qkv",qkv);
                    check("z",z);
                    check("a",gates);
                    check("b",gates);
                    affine(prefix+"out_proj",z,input);
                    return Block{true,ple,false};
                };
                auto attention_layout=[&](int input,int query,int kv,int index,int output,bool flash){
                    auto prefix=layer+"self_attn.";
                    affine(prefix+"q_proj",input,query);
                    affine(prefix+"k_proj",input,kv);
                    affine(prefix+"v_proj",input,kv);
                    affine(prefix+"indexer.index_qk_proj",input,index);
                    affine(prefix+"o_proj",output,input);
                    return Block{false,false,flash};
                };
#include "rattle/layout.inc"
            };
            if(i<depth) blocks[i]=layout(i);
            if(i<depth && blocks[i].linear && gdn8){
                auto prefix=root+"layers."+to_string(i)+".linear_attn.in_proj_";
                for(string suffix:{".weight",".scales",".biases"}){
                    auto& q=arrays.at(prefix+"qkv"+suffix);
                    auto& z=arrays.at(prefix+"z"+suffix);
                    auto& a=arrays.at(prefix+"a"+suffix);
                    auto& b=arrays.at(prefix+"b"+suffix);
                    auto packed=pack_projections({q,z,a,b});
                    size_t offset=0;
                    for(auto part:{&q,&z,&a,&b}){
                        part->copy_shared_buffer(packed,part->strides(),part->flags(),part->size(),offset);
                        offset+=part->size();
                    }
                    arrays.emplace(prefix+"packed"+suffix,packed);
                }
            }
            auto& router=at(mlp+"gate.weight");
            if(router.shape()!=gbr::Shape{256,2048} || router.dtype()!=gbr::float16)
                throw runtime_error("Unexpected router layout "+mlp);
            auto p=mlp+"switch_mlp.";
            auto gate=p+"gate_proj",up=p+"up_proj",both=p+"gate_up";
            int bits=i==depth?4:routed_bits;
            validate(gate,2048,512,64,bits,true);
            validate(up,2048,512,64,bits,true);
            validate(p+"down_proj",512,2048,64,bits,true);
            validate(mlp+"shared_expert.gate_proj",2048,512,128,8,false);
            validate(mlp+"shared_expert.up_proj",2048,512,128,8,false);
            validate(mlp+"shared_expert.down_proj",512,2048,128,8,false);
            validate(mlp+"shared_expert_gate",2048,1,64,8,false);
            for(string suffix:{".weight",".scales",".biases"}){
                auto packed=pack_projections({at(gate+suffix),at(up+suffix)});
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
                if(group!=64 || (routed_bits==4?bits!=8:(bits!=4 && bits!=5 && bits!=6)) ||
                   weight.dtype()!=gbr::uint32 || weight.shape()!=gbr::Shape{outputs,width*bits/32} ||
                   scales.dtype()!=gbr::float16 || biases.dtype()!=gbr::float16 ||
                   scales.shape()!=gbr::Shape{outputs,width/group} || biases.shape()!=scales.shape())
                    throw runtime_error("Unexpected HC projection layout "+key);
            };
            auto& norm=at(p+"hc_norm.weight");
            if(norm.size()!=8192 || norm.dtype()!=gbr::float16)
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
            if(formats.at(name)!=pair{64,bits} || w.dtype()!=gbr::uint32 ||
               w.shape()!=gbr::Shape{n,k*bits/32} || s.shape()!=gbr::Shape{n,k/64} ||
               b.shape()!=s.shape() || s.dtype()!=gbr::float16 || b.dtype()!=gbr::float16)
                throw runtime_error("Unexpected draft affine layout "+name);
        };
        draft_affine(head,2048,248320,6);
        draft_affine("mtp.fc_hidden",2048,2048,draft_bits);
        draft_affine("mtp.fc_embedding",2048,2048,draft_bits);
        string attn="mtp.layers.0.self_attn.";
        draft_affine(attn+"q_proj",2048,8192,draft_bits);
        draft_affine(attn+"o_proj",4096,2048,draft_bits);
        draft_affine(attn+"k_proj",2048,512,draft_bits);
        draft_affine(attn+"v_proj",2048,512,draft_bits);
        draft_affine(attn+"indexer.index_qk_proj",2048,640,draft_bits);
        if(at("mtp.pre_fc_norm_embedding.weight").size()!=2048 ||
           at("mtp.pre_fc_norm_hidden.weight").size()!=8192)
            throw runtime_error("Unexpected draft normalization layout");
        // A shared affine layout allows one projection without requantizing.
        // Keep the original views for independently adapted LoRA branches.
        for(int i=0;i<depth;i++) for(string side:{"attn","mlp"}){
            auto p=root+"layers."+to_string(i)+"."+side+"_hyper_connection.";
            validate_hc(p,true);
            auto down=p+"input_mix_weight_down",inject=p+"block_inject_weight",both=p+"packed_hc";
            if(!formats.contains(down) || !formats.contains(inject) || formats.at(down)!=formats.at(inject)) continue;
            auto [group,bits]=formats.at(down);
            if(group!=64 || (bits!=5 && bits!=6)) continue;
            for(string suffix:{".weight",".scales",".biases"}){
                auto& d=arrays.at(down+suffix);
                auto& j=arrays.at(inject+suffix);
                auto packed=pack_projections({d,j});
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
                      (v.dtype()==gbr::float16 || v.dtype()==gbr::float32);
            if(!norm) continue;
            auto storage=gbr::allocator::malloc(v.size()*sizeof(float));
            auto dst=static_cast<float*>(storage.buffer().raw_ptr());
            auto shift=[&](auto src){
                for(size_t i=0;i<v.size();i++) dst[i]=float(src[i])+1.f;
            };
            if(v.dtype()==gbr::float16) shift(v.data<__fp16>());
            else shift(v.data<float>());
            prepared.emplace(key,A(std::move(storage),v.shape(),gbr::float32));
        }
        auto read64=[&](string key,int n){
            auto& a=at(ple+key);
            if(a.dtype()!=gbr::int64 || a.size()!=size_t(n)) throw runtime_error("Invalid PLE metadata");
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
    A linear(const string& p,const A& x,bool verifying=false,bool activate=false) const {
        auto& w=at(p+".weight");
        auto it=adapters.find(p);
        bool quantized=w.dtype()==gbr::uint32;
        bool adapted=it!=adapters.end();
        auto dense_weight=[&](const A& input){return native::dense_projection(gbr::contiguous(input),w,verifying);};
        auto quant_weight=[&](const A& input,bool fused){
            auto [gs,bits]=formats.at(p);
            return native::prompt_gemm(input,w,at(p+".scales"),at(p+".biases"),gs,bits,verifying,fused);
        };
        auto add_adapter=[&](const A& input,const A& base){
            auto& [a,b]=it->second;
            return native::lora(gbr::contiguous(input),a,b,base);
        };
        auto activate_down=hc::activate;
#include "rattle/weight_projection.inc"
    }
    vector<A> routed(const string& p,const A& x,const A& idx,const A& scores) const {
        int n=x.shape(0);
        // Grouped MMA rounds each dequantized weight to half, unlike the short FP32 dot.
        auto mode=rattle::rattle_expert_layout(n);
        bool ordered=mode!=0,grouped=mode==2;
        auto flat=gbr::reshape(idx,{-1});
        auto layout=grouped?route_permutation<true>(flat):ordered?route_permutation(flat):vector<A>{};
        auto experts=ordered?layout[0]:idx;
        const auto& tokens=ordered?layout[1]:idx;
        vector<A> blocks;
        if(grouped) blocks={layout[3],layout[4]};
        auto project=[&](const string& name,const A& activation,bool gate){
            auto& w=at(name+".weight");
            auto& s=at(name+".scales");
            auto& b=at(name+".biases");
            int bits=formats.at(name).second;
            if(!grouped){
                auto result=native::expert_rows(activation,experts,tokens,w,s,b,bits);
                return gate?native::expert_swiglu(result):result;
            }
            return gate?native::expert_matrix<true>(activation,tokens,blocks,w,s,b,bits):
                        native::expert_matrix(activation,tokens,blocks,w,s,b,bits);
        };
        auto gated=project(p+"gate_up",x,true);
        auto out=project(p+"down_proj",gated,false);
        vector<A> routed{gbr::contiguous(out),scores};
        if(ordered) routed.push_back(layout[2]);
        return routed;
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
