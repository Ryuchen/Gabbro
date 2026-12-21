#pragma once
#include "metal.h"
#include "safetensors.h"
#include "expert_gather.h"
#include "lora.h"
#include <cstring>
#include <future>
#include <dispatch/dispatch.h>
#include <mach/vm_page_size.h>

struct Weights {
    static void pack_projections(unordered_map<string,A>& arrays,const string& target,
                                 initializer_list<string> sources,bool routed){
        constexpr auto& suffixes=rattle::model::weight_suffixes;
        auto count=sources.size();
        string suffix;
        auto select_component=[&](unsigned i){suffix=suffixes[i];};
        auto part=[&](unsigned i)->A&{return arrays.at(sources.begin()[i]+suffix);};
        auto part_rank=[&]{return part(0).ndim();};
        auto part_rows=[&](unsigned i,int axis){return part(i).shape(axis);};
        auto part_bytes=[&](unsigned i){return part(i).nbytes();};
        auto part_size=[&](unsigned i){return part(i).size();};
        auto experts=[&]{return part(0).shape(0);};
        optional<A> packed;
        char* dst=nullptr;
        auto allocate=[&](unsigned axis,int rows,size_t bytes){
            MemoryBudget::current().check("Model load",bytes);
            auto shape=part(0).shape();
            shape.at(axis)=rows;
            packed.emplace(gbr::allocator::malloc(bytes),shape,part(0).dtype());
            dst=packed->data<char>();
        };
        auto copy_part=[&](unsigned i,size_t offset,size_t bytes){
            memcpy(dst,part(i).data<char>()+offset,bytes);
            dst+=bytes;
        };
        auto publish=[&]{arrays.emplace(target+suffix,*packed);};
        auto alias=[&](unsigned i,size_t offset){
            auto& a=part(i);
            a.copy_shared_buffer(*packed,a.strides(),a.flags(),a.size(),offset);
        };
        auto retire=[&](unsigned i){arrays.erase(sources.begin()[i]+suffix);};
#include "rattle/weight_pack.inc"
    }

    static string tensor_name(const string& key){
        constexpr auto& names=rattle::model::weight_prefixes;
        auto prefixes=size(names);
        auto starts_with=[&](unsigned i){return key.starts_with(names[i]);};
        auto prefix_length=[&](unsigned i){return string_view(names[i]).size();};
        auto draft_at=[&](unsigned offset){return string_view(key).substr(offset).starts_with(rattle::model::draft_prefix);};
        auto offset=[&]{
#include "rattle/weight_name.inc"
        };
        return key.substr(offset());
    }
    struct Block {bool linear,ple,flash;};
    static constexpr int depth=rattle::model::layers;
    array<Block,depth> blocks;
    bool gdn8=false;
    string root=rattle::model::weight_prefixes[0];
    const string ple=root+rattle::model::ple_embedding;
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
        int rows,weight_width,parameter_width,hidden,prev,older,hits;
    };
    mutable vector<HotRow> hot;
    mutable vector<A> coarse_head;


    const A& at(const string& name) const {
        auto it=arrays.find(name);
        if(it==arrays.end()) throw runtime_error("Missing tensor "+name);
        return it->second;
    }
    void bind_affine(vector<A>& inputs,initializer_list<string> projections) const {
        auto count=projections.size();
        auto bind_weight=[&](unsigned i){inputs.push_back(at(projections.begin()[i]+".weight"));};
        auto bind_scales=[&](unsigned i){inputs.push_back(at(projections.begin()[i]+".scales"));};
        auto bind_biases=[&](unsigned i){inputs.push_back(at(projections.begin()[i]+".biases"));};
#include "rattle/affine_bind.inc"
    }
    static constexpr auto requirement="Expected Qwen4-35B-A3B-oQ3e-mtp or Qwen4-35B-A3B-oQ4e-mtp (7 MLX shards)";
    static bool repository(string_view name){
        for(string_view file:rattle::model::model_files) if(name==file) return true;
        return false;
    }
    static unsigned input_bits(J config){
        auto type=get(config,"model_type");
        auto text=get(config,"text_config"),quant=get(config,"quantization");
        bool family=json_object_is_type(type,json_type_string) && str(type)==rattle::model::family;
        bool affine=json_object_is_type(get(quant,"mode"),json_type_string) && str(get(quant,"mode"))==rattle::model::quantization_mode;
        int bits=num(quant,"bits");
        auto hidden_size=[&]{return num(text,"hidden_size");};
        auto num_hidden_layers=[&]{return num(text,"num_hidden_layers");};
        auto num_attention_heads=[&]{return num(text,"num_attention_heads");};
        auto num_key_value_heads=[&]{return num(text,"num_key_value_heads");};
        auto head_dim=[&]{return num(text,"head_dim");};
        auto vocab_size=[&]{return num(text,"vocab_size");};
        auto num_experts=[&]{return num(text,"num_experts");};
        auto num_experts_per_tok=[&]{return num(text,"num_experts_per_tok");};
        auto moe_intermediate_size=[&]{return num(text,"moe_intermediate_size");};
        auto split_ngram_parts=[&]{return num(text,"split_ngram_parts");};
        auto mtp_num_hidden_layers=[&]{return num(text,"mtp_num_hidden_layers");};
        auto group_size=[&]{return num(quant,"group_size");};
        auto head_bits=[&]{return num(get(quant,rattle::model::language_head),"bits");};
        auto draft_bits=[&]{return num(get(quant,rattle::model::draft_hidden),"bits");};
#include "rattle/model_config.inc"
    }
    template<class Visitor>
    static bool visit_shards(Visitor visit_shard){
        constexpr unsigned count=size(rattle::model::shards);
#include "rattle/model_shards.inc"
    }
    static bool available(const filesystem::path& dir){
        Json config(json_object_from_file((dir/"config.json").c_str()),json_object_put);
        auto precision=input_bits(config.get());
        constexpr auto files=size(rattle::model::tokenizer_files);
        auto tokenizer_exists=[&](unsigned i){return filesystem::is_regular_file(dir/rattle::model::tokenizer_files[i]);};
        auto shards_exist=[&]{
            return visit_shards([&](unsigned i){return filesystem::is_regular_file(dir/rattle::model::shards[i]);});
        };
#include "rattle/model_files.inc"
    }
    static constexpr int max_context=rattle::model::max_context;
    static int context_limit(J config){
        auto text=get(config,"text_config");
        int native=num(text?text:config,"max_position_embeddings");
        return rattle::rattle_model_context(max(0,native),max_context);
    }
    int context;
    static constexpr int width=rattle::model::hidden,end_id=rattle::model::end_id,stop_id=rattle::model::first_special;
    string head=rattle::model::language_head;
    unordered_map<string,pair<A,A>> adapters;

    static A adapter_matrix(const A& source,bool transpose,optional<float> scale={}){
        auto shape=source.shape();
        auto dtype=source.dtype();
        bool scaled=scale.has_value();
        auto prepare=[&]{
            auto transpose_shape=[&](unsigned a,unsigned b){swap(shape.at(a),shape.at(b));};
            auto float_output=[&]{dtype=gbr::float32;};
#include "rattle/adapter_storage.inc"
        };
        if(!prepare()) return source;
        auto storage=gbr::allocator::malloc(source.size()*dtype.size());
        auto read=[&](auto input){
            using T=remove_cv_t<remove_pointer_t<decltype(input)>>;
            auto raw=storage.buffer().raw_ptr();
            auto rows=source.shape(0),columns=source.shape(1);
            auto factor=[&]{return *scale;};
            auto input_value=[&](size_t i){return float(input[i]);};
            auto store_scaled=[&](size_t j,double value){static_cast<float*>(raw)[j]=float(value);};
            auto copy_value=[&](size_t i,size_t j){static_cast<T*>(raw)[j]=input[i];};
#include "rattle/adapter_layout.inc"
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
        auto options=[&]{
            constexpr auto& fields=rattle::model::adapter_flags;
            constexpr auto& per_layer=rattle::model::adapter_patterns;
            auto flags=size(fields),patterns=size(per_layer);
            bool has_peft=get(cfg,"peft_type");
            auto peft_lora=[&]{return str(get(cfg,"peft_type"))==rattle::model::peft_type;};
            auto has_bias=[&]{return get(cfg,"bias")!=nullptr;};
            auto no_bias=[&]{return str(get(cfg,"bias"))==rattle::model::bias_mode;};
            auto variant=[&](unsigned i){return bool(json_object_get_boolean(get(cfg,fields[i])));};
            string_view option;
            auto read_option=[&](unsigned i){
                J value=get(cfg,per_layer[i]);
                if(!value) return false;
                option=json_object_to_json_string_ext(value,JSON_C_TO_STRING_PLAIN);
                return true;
            };
            auto empty_map=[&]{return option=="{}";};
            auto empty_list=[&]{return option=="[]";};
            auto has_type=[&]{return get(cfg,"fine_tune_type")!=nullptr;};
            auto mlx_lora=[&]{return str(get(cfg,"fine_tune_type"))==rattle::model::mlx_type;};
            auto invalid_plain=[]{throw invalid_argument("Expected plain LoRA");};
            auto invalid_variant=[]{throw invalid_argument("Unsupported LoRA variant");};
            auto invalid_pattern=[]{throw invalid_argument("Per-layer LoRA options unsupported");};
            auto invalid_type=[]{throw invalid_argument("Unsupported adapter type");};
#include "rattle/adapter_options.inc"
        };
        bool peft=options();
        static_assert(size(rattle::model::adapter_files)==size(rattle::model::adapter_left));
        static_assert(size(rattle::model::adapter_files)==size(rattle::model::adapter_right));
        string_view left=rattle::model::adapter_left[peft];
        auto tensors=safetensors::Reader(path+rattle::model::adapter_files[peft]).load();
        auto count=tensors.size();
        auto it=tensors.begin();
        string name;
        const A* second=nullptr;
        auto is_left=[&]{return it->first.ends_with(left);};
        auto read_pair=[&]{
            name=it->first.substr(0,it->first.size()-left.size());
            auto found=tensors.find(name+rattle::model::adapter_right[peft]);
            if(found==tensors.end()) return false;
            second=&found->second;
            return true;
        };
        auto missing_pair=[]{throw invalid_argument("Missing LoRA B");};
        constexpr string_view prefix=rattle::model::adapter_prefix;
        auto base_prefix=[&]{return name.starts_with(prefix);};
        auto strip_base=[&]{name.erase(0,prefix.size());};
        auto model_prefix=[&]{return name.starts_with(rattle::model::weight_prefixes[3]);};
        auto qualify=[&]{name=rattle::model::weight_prefixes[2]+name;};
        auto known_weight=[&]{return arrays.contains(name+".weight");};
        auto embedding=[&]{return name.ends_with(rattle::model::embedding_target);};
        auto draft=[&]{return name.starts_with(rattle::model::draft_prefix);};
        auto routed=[&]{return name.find(rattle::model::routed_target)!=string::npos;};
        auto invalid_target=[&]{throw invalid_argument("Unsupported adapter target "+name);};
        auto dimensions=[&](unsigned i){
            const A* matrices[]={&at(name+".weight"),&it->second,second};
            return matrices[i]->ndim();
        };
        auto invalid_rank=[]{throw invalid_argument("Expected linear adapter");};
        auto quantized=[&]{return formats.contains(name);};
        auto bind_pair=[&](bool quantized){
            auto& base=at(name+".weight");
            auto& a=it->second;
            auto& b=*second;
            int rows=base.shape(0);
            auto dense_columns=[&]{return base.shape(1);};
            auto scale_columns=[&]{return at(name+".scales").shape(1);};
            auto group_size=[&]{return formats.at(name).first;};
            auto left_axis=[&](int i){return a.shape(i);};
            auto right_axis=[&](int i){return b.shape(i);};
            auto alpha=[&]{return json_object_get_double(get(cfg,"lora_alpha"));};
            auto adapter_scale=[&]{return json_object_get_double(get(get(cfg,"lora_parameters"),"scale"));};
            auto finite=[](double scale){return isfinite(scale);};
            auto invalid_dimensions=[&]{throw invalid_argument("Adapter dimensions do not match "+name);};
            auto invalid_scale=[]{throw invalid_argument("Invalid LoRA scale");};
            auto install=[&](bool transpose,double scale){
                adapters.emplace(name,make_pair(adapter_matrix(a,transpose),adapter_matrix(b,transpose,float(scale))));
            };
#include "rattle/adapter_config.inc"
        };
        auto advance=[&]{++it;};
        auto pair_count=[&]{return adapters.size();};
        auto incomplete=[]{throw invalid_argument("Incomplete LoRA tensor pairs");};
#include "rattle/adapter_pairs.inc"
    }

    explicit Weights(const string& path) {
        auto config=own(json_object_from_file((path+"/config.json").c_str()));
        auto precision=input_bits(config.get());
        if(!precision) throw invalid_argument(requirement);
        gdn8=precision==rattle::model::gdn_bits;
        context=context_limit(config.get());
        auto quant=get(config.get(),"quantization");
        int routed_bits=num(quant,"bits"),draft_bits=num(get(quant,rattle::model::draft_hidden),"bits");
        hot.resize(rattle::model::hot_slots);
        gbr::set_cache_limit(rattle::model::cache_bytes);
        visit_shards([&](int i){
            string file=path+"/"+rattle::model::shards[i];
            safetensors::Reader shard(file);
            const char* mapping=nullptr;
            auto count=shard.tensors.size();
            auto is_table=[&](unsigned j){return shard.tensors[j].name.starts_with(ple+rattle::model::ple_shards);};
            auto map_table=[&](unsigned j){
                auto& tensor=shard.tensors[j];
                if(!mapping) mapping=files.emplace_back(make_unique<safetensors::Mapping>(shard.file.fd,shard.size))->data;
                if(!tables.emplace(tensor.name,make_pair(mapping+tensor.offset,tensor.bytes)).second)
                    throw runtime_error("Duplicate PLE tensor");
            };
            string key;
            optional<A> value;
            auto resolve_name=[&](unsigned j){key=tensor_name(shard.tensors[j].name);};
            auto vision_name=[&]{return key.starts_with(rattle::model::vision_prefix);};
            auto language_name=[&]{return key.starts_with(rattle::model::weight_prefixes[2]);};
            auto draft_name=[&]{return key.starts_with(rattle::model::draft_prefix);};
            auto shard_name=[&]{return key.find(rattle::model::shard_suffix)!=string::npos;};
            auto nested_draft=[&]{return key.find(rattle::model::nested_draft)!=string::npos;};
            auto load_tensor=[&](unsigned j){value=shard.read(shard.tensors[j],true);};
            auto convolution=[&]{return key.ends_with(rattle::model::conv_suffix);};
            auto normalization=[&]{return key.ends_with(rattle::model::norm_suffix);};
            auto scales=[&](unsigned i){return key.ends_with(rattle::model::weight_suffixes[i]);};
            auto check_conv=[&](int channels,int kernel,int groups){
                if(value->shape()!=gbr::Shape{channels,kernel,groups})
                    throw runtime_error("Unexpected GDN convolution layout");
            };
            auto check_norm=[&](size_t width){
                if(value->size()!=width) throw runtime_error("Unexpected GDN normalization layout");
            };
            auto read_format=[&](unsigned j,unsigned suffix){
                auto width=string_view(rattle::model::weight_suffixes[suffix]).size();
                auto& stored=shard.tensors[j].name;
                string prefix=key.substr(0,key.size()-width);
                auto resolve=[&]{
                    J q=nullptr;
                    bool renamed=stored!=key;
                    auto lookup_stored=[&]{return (q=get(quant,stored.substr(0,stored.size()-width)))!=nullptr;};
                    auto lookup_canonical=[&]{return (q=get(quant,prefix))!=nullptr;};
                    auto use_default=[&]{q=quant;};
                    auto affine_mode=[&]{return str(get(q,"mode"))==rattle::model::quantization_mode;};
                    auto weight_bits=[&]{return max(0,num(q,"bits"));};
                    auto group_size=[&]{return max(0,num(q,"group_size"));};
                    auto record_format=[&](int group,int bits){formats.emplace(prefix,make_pair(group,bits));};
#include "rattle/quant_format.inc"
                };
                if(!resolve()) throw runtime_error("Invalid affine quantization");
            };
            auto publish_tensor=[&]{
                if(!arrays.emplace(key,std::move(*value)).second) throw runtime_error("Duplicate tensor: "+key);
            };
#include "rattle/weight_read.inc"
            MemoryBudget::current().check("Model load");
            cerr<<"Loaded shard "<<i+1<<"/"<<size(rattle::model::shards)<<"\n";
            return true;
        });
        auto projection_layout=[&](const string& name,int k,int n,int group,int bits,bool routed,int hc){
            auto& w=at(name+".weight");
            auto& s=at(name+".scales");
            auto& b=at(name+".biases");
            auto format_matches=[&](int size,int width){return formats.at(name)==pair{size,width};};
            auto matches=[](const A& a,int experts,int rows,int columns){
                return a.shape()==(experts?gbr::Shape{experts,rows,columns}:gbr::Shape{rows,columns});
            };
            auto weight_matches=[&](int e,int r,int c){return w.dtype()==gbr::uint32 && matches(w,e,r,c);};
            auto scales_match=[&](int e,int r,int c){return s.dtype()==gbr::float16 && matches(s,e,r,c);};
            auto biases_match=[&](int e,int r,int c){return b.dtype()==gbr::float16 && matches(b,e,r,c);};
#include "rattle/projection_layout.inc"
        };
        auto prepare_layer=[&](unsigned i,bool draft){
            string mlp=(draft?rattle::model::draft_root:root+"layers."+to_string(i)+".")+"mlp.";
            auto validate=[&](const string& name,int k,int n,int group,int bits,bool routed){
                if(!projection_layout(name,k,n,group,bits,routed,0))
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
                    auto key=[&](unsigned i){return prefix+rattle::model::projection_names[i];};
                    auto check_fixed=[&](unsigned i,int width,int group,int bits){
                        validate(key(i),input,width,group,bits,false);
                    };
                    auto check_affine=[&](unsigned i,int width){affine(key(i),input,width);};
                    auto check_output=[&]{affine(prefix+"out_proj",z,input);};
#include "rattle/gdn_weights.inc"
                    return Block{true,ple,false};
                };
                auto attention_weight=[&](unsigned index,int input,int output){
                    constexpr auto& names=rattle::model::attention_weights;
                    affine(layer+"self_attn."+names[index],input,output);
                };
                auto attention_layout=[](bool flash){return Block{false,false,flash};};
#include "rattle/layout.inc"
            };
            auto prepare_block=[&]{blocks[i]=layout(i);return blocks[i].linear;};
            int routed=routed_bits;
            auto pack_gdn=[&](unsigned qkv,unsigned z,unsigned a,unsigned b){
                auto prefix=root+"layers."+to_string(i)+".linear_attn.";
                auto key=[&](unsigned slot){return prefix+rattle::model::projection_names[slot];};
                pack_projections(arrays,prefix+rattle::model::packed_gdn,{key(qkv),key(z),key(a),key(b)},false);
            };
            auto check_router=[&](int experts,int width){
                auto& router=at(mlp+"gate.weight");
                if(router.shape()!=gbr::Shape{experts,width} || router.dtype()!=gbr::float16)
                    throw runtime_error("Unexpected router layout "+mlp);
            };
            auto expert_key=[&](unsigned slot){return mlp+rattle::model::mlp_parts[slot];};
            auto check_projection=[&](unsigned index,int input,int output,int group,int bits,bool expert){
                validate(expert_key(index),input,output,group,bits,expert);
            };
            auto pack_experts=[&](unsigned left,unsigned right){
                auto both=mlp+rattle::model::packed_experts;
                auto first=expert_key(left);
                pack_projections(arrays,both,{first,expert_key(right)},true);
                formats.emplace(both,formats.at(first));
            };
#include "rattle/weight_layout.inc"
        };
        // The HC kernels index packed rows directly, including the final mixer.
        auto validate_hc=[&](const string& p,bool inject){
            auto projection=[&](unsigned i,int width,int outputs,int group){
                auto key=p+rattle::model::mix_parts[i];
                if(!projection_layout(key,width,outputs,group,formats.at(key).second,false,routed_bits))
                    throw runtime_error("Unexpected HC projection layout "+key);
            };
            auto check_norm=[&](size_t size){
                auto& norm=at(p+"hc_norm.weight");
                if(norm.size()!=size || norm.dtype()!=gbr::float16)
                    throw runtime_error("Unexpected HC norm layout "+p);
            };
#include "rattle/hc_layout.inc"
        };
        auto check_mixer=[&](bool draft){
            validate_hc((draft?string(rattle::model::draft_prefix):root)+"hyper_connection_mixer.",false);
        };
        auto draft_affine=[&](const string& name,int k,int n,int bits){
            if(!projection_layout(name,k,n,rattle::model::draft_group,bits,false,0))
                throw runtime_error("Unexpected draft affine layout "+name);
        };
        auto check_head=[&](int k,int n,int bits){draft_affine(head,k,n,bits);};
        string attn=string(rattle::model::draft_root)+"self_attn.";
        auto check_hidden=[&](int k,int n){draft_affine(rattle::model::draft_hidden,k,n,draft_bits);};
        auto check_embedding=[&](int k,int n){draft_affine(rattle::model::draft_embedding,k,n,draft_bits);};
        auto check_attention=[&](unsigned i,int k,int n){draft_affine(attn+rattle::model::attention_weights[i],k,n,draft_bits);};
        auto check_norms=[&](size_t embedding,size_t hidden){
            if(at(rattle::model::draft_norms[0]).size()!=embedding ||
               at(rattle::model::draft_norms[1]).size()!=hidden)
                throw runtime_error("Unexpected draft normalization layout");
        };
        auto prepare_hc=[&](unsigned i,bool draft,bool mlp,unsigned first,unsigned second){
            auto base=draft?rattle::model::draft_root:root+"layers."+to_string(i)+".";
            auto side=mlp?"mlp":"attn";
            auto p=base+side+"_hyper_connection.";
            validate_hc(p,true);
            auto down=p+rattle::model::mix_parts[first],inject=p+rattle::model::mix_parts[second];
            auto both=p+rattle::model::packed_mix;
            auto [group,bits]=formats.at(down);
            auto [other_group,other_bits]=formats.at(inject);
            if(!rattle::rattle_pack_hc(draft,group,bits,other_group,other_bits)) return;
            pack_projections(arrays,both,{down,inject},false);
            formats.emplace(both,formats.at(down));
        };
#include "rattle/weight_schedule.inc"
        // Keep constant FP32 operations outside the per-token replay graph.
        auto it=arrays.begin();
        auto total=arrays.size();
        auto is_weight=[&]{return it->first.ends_with(rattle::model::weight_suffixes[0]);};
        auto is_norm=[&]{return it->first.find(rattle::model::norm_fragment)!=string::npos;};
        auto is_vision=[&]{return it->first.starts_with(rattle::model::vision_prefix);};
        auto elements=[&]{return it->second.size();};
        auto half_input=[&]{return it->second.dtype()==gbr::float16;};
        auto float_input=[&]{return it->second.dtype()==gbr::float32;};
        auto shift=[&](auto src){
            auto& [key,v]=*it;
            auto count=v.size();
            auto storage=gbr::allocator::malloc(count*sizeof(float));
            auto dst=static_cast<float*>(storage.buffer().raw_ptr());
            auto read_norm=[&](unsigned i){return float(src[i]);};
            auto store_norm=[&](unsigned i,double value){dst[i]=float(value);};
#include "rattle/prepare_norm.inc"
            prepared.emplace(key,A(std::move(storage),v.shape(),gbr::float32));
        };
        auto shift_half=[&]{shift(it->second.data<__fp16>());};
        auto shift_float=[&]{shift(it->second.data<float>());};
        auto advance=[&]{++it;};
#include "rattle/norm_schedule.inc"
        auto read64=[&](string key,int n){
            auto& a=at(ple+key);
            if(a.dtype()!=gbr::int64 || a.size()!=size_t(n)) throw runtime_error("Invalid PLE metadata");
            return vector<int64_t>(a.data<int64_t>(),a.data<int64_t>()+n);
        };
        auto load_multipliers=[&](int n){mult=read64("layer_multipliers",n);};
        auto load_sizes=[&](int n){sizes=read64("ngram_heads_vocab_sizes",n);};
        auto load_offsets=[&](int n){offsets=read64("ngram_heads_offsets",n);};
        auto part=[&](unsigned i,const string& suffix)->const auto&{
            return tables.at(ple+rattle::model::ple_shards+to_string(i)+suffix);
        };
        auto weight_bytes=[&](unsigned i){return part(i,".weight").second;};
        auto scale_bytes=[&](unsigned i){return part(i,".scales").second;};
        auto bias_bytes=[&](unsigned i){return part(i,".biases").second;};
        auto bind_part=[&](unsigned i,size_t end){
            parts.push_back({part(i,".weight").first,part(i,".scales").first,part(i,".biases").first});
            ends.push_back(end);
        };
        auto head_size=[&](unsigned i){return uint64_t(sizes[i]);};
        auto head_offset=[&](unsigned i){return uint64_t(offsets[i]);};
        auto invalid_part=[]{throw runtime_error("Invalid PLE quantization");};
        auto invalid_head=[]{throw runtime_error("Invalid PLE dimensions");};
#include "rattle/ple_tables.inc"
        tables.clear();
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
        unsigned rows=x.shape(0);
        vector<A> layout,routed;
        auto order_tokens=[&]{layout=route_permutation(gbr::reshape(idx,{-1}));};
        auto group_tokens=[&]{layout=route_permutation<true>(gbr::reshape(idx,{-1}));};
        auto layout_item=[&](unsigned i){return layout.at(i);};
        auto blocks_at=[&](unsigned first,unsigned second){return vector<A>{layout.at(first),layout.at(second)};};
        auto row_product=[&](const A& input,const A& ids,const A& tokens,bool gate){
            auto name=p+(gate?"gate_up":"down_proj");
            return native::expert_rows(input,ids,tokens,at(name+".weight"),at(name+".scales"),
                                       at(name+".biases"),formats.at(name).second);
        };
        auto matrix=[&](const string& name,auto project,const A& input,const A& tokens,const vector<A>& blocks){
            return project(input,tokens,blocks,at(name+".weight"),at(name+".scales"),
                           at(name+".biases"),formats.at(name).second);
        };
        auto matrix_gate=[&](const A& input,const A& tokens,const vector<A>& blocks){
            return matrix(p+"gate_up",native::expert_matrix<true>,input,tokens,blocks);
        };
        auto matrix_down=[&](const A& input,const A& tokens,const vector<A>& blocks){
            return matrix(p+"down_proj",native::expert_matrix<false>,input,tokens,blocks);
        };
        auto swiglu=[](const A& gated){return native::expert_swiglu(gated);};
        auto bind_output=[&](const A& output){routed.push_back(gbr::contiguous(output));};
        auto bind_scores=[&]{routed.push_back(scores);};
        auto bind_inverse=[&](unsigned i){routed.push_back(layout.at(i));};
#include "rattle/expert_layout.inc"
        return routed;
    }
    Packed read_rows(const vector<int>& ids,int prev,int older) const {
        size_t count=ids.size();
        Packed packed{};
        auto allocate_rows=[&](int n,int words,int groups,int hidden){
            packed.rows=n;
            packed.weight_width=words;
            packed.parameter_width=groups;
            packed.hidden=hidden;
            packed.w.resize(size_t(n)*words);
            packed.s.resize(size_t(n)*groups);
            packed.b.resize(packed.s.size());
        };
        auto multiplier=[&](unsigned i){return uint64_t(mult[i]);};
        auto next_id=[&](unsigned i){return ids[i];};
        auto head_offset=[&](unsigned i){return offsets[i];};
        auto vocabulary=[&](unsigned i){return sizes[i];};
        auto cached_key=[&](unsigned i){return hot[i].key;};
        auto parts_count=ends.size();
        auto part_end=[&](unsigned part){return ends[part];};
        auto load=[&](HotRow& slot,uint64_t index,unsigned part,size_t weights,size_t params){
            auto& table=parts[part];
            memcpy(slot.weights,table.weights+weights,sizeof(slot.weights));
            memcpy(slot.scales,table.scales+params,sizeof(slot.scales));
            memcpy(slot.biases,table.biases+params,sizeof(slot.biases));
            slot.key=index;
        };
        auto fill_slot=[&](unsigned i,uint64_t index,unsigned part,size_t weights,size_t params){
            load(hot[i],index,part,weights,params);
        };
        auto copy_slot=[&](unsigned i,size_t weights,size_t params){
            const auto& slot=hot[i];
            memcpy(packed.w.data()+weights,slot.weights,sizeof(slot.weights));
            memcpy(packed.s.data()+params,slot.scales,sizeof(slot.scales));
            memcpy(packed.b.data()+params,slot.biases,sizeof(slot.biases));
        };
        struct Miss {
            uint64_t index;
            unsigned slot,part,row,dst,source;
        };
        vector<Miss> misses;
        vector<unsigned> runs;
        vector<HotRow> fetched;
        auto queue_row=[&](unsigned slot,uint64_t index,unsigned part,unsigned row,unsigned dst){
            misses.push_back({index,slot,part,row,dst,0});
        };
        auto order_rows=[&]{
            sort(misses.begin(),misses.end(),[](const Miss& a,const Miss& b){return a.index<b.index;});
            return misses.size();
        };
        auto row_key=[&](unsigned i){return misses[i].index;};
        auto row_page=[&](unsigned i){
            const auto& m=misses[i];
            return uintptr_t(parts[m.part].weights+64ull*m.row)/vm_page_size;
        };
        auto start_run=[&](unsigned i){runs.push_back(i);};
        auto assign_row=[&](unsigned i,unsigned source){misses[i].source=source;};
        auto fetch_runs=[&]{
            runs.push_back(misses.size());
            fetched.resize(misses.size());
            auto fetch=[&](size_t group){
                for(unsigned i=runs[group];i<runs[group+1];++i){
                    const auto& m=misses[i];
                    if(m.source==i) load(fetched[i],m.index,m.part,64ull*m.row,8ull*m.row);
                }
            };
            dispatch_apply_f(runs.size()-1,DISPATCH_APPLY_AUTO,&fetch,[](void* context,size_t group){
                (*static_cast<decltype(fetch)*>(context))(group);
            });
        };
        auto scatter_rows=[&]{
            for(const auto& m:misses){
                hot[m.slot]=fetched[m.source];
                copy_slot(m.slot,16ull*m.dst,4ull*m.dst);
            }
        };
        auto publish_history=[&](unsigned last,unsigned before,unsigned hits){
            packed.prev=last;
            packed.older=before;
            packed.hits=hits;
        };
#include "rattle/ple_lookup.inc"
        return packed;
    }

};
