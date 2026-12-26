#pragma once
#include "weights.h"
#include "ane/ane_hybrid.h"

namespace ane = gabbro::quant_matmul;

enum class AneMode {off,prompt,on};

struct AneUsage {
    int64_t calls=0,prompt=0,decode=0,expert_rows=0;
    int64_t flash_calls=0,flash_bytes=0,flash_payload=0;
    double elapsed=0;
    string fields(const AneUsage& before) const {
        return "\"ane_calls\":"+to_string(calls-before.calls)+
            ",\"ane_prompt_rows\":"+to_string(prompt-before.prompt)+
            ",\"ane_decode_rows\":"+to_string(decode-before.decode)+
            ",\"ane_flash_calls\":"+to_string(flash_calls-before.flash_calls)+
            ",\"ane_flash_bytes\":"+to_string(flash_bytes-before.flash_bytes)+
            ",\"ane_flash_payload\":"+to_string(flash_payload-before.flash_payload)+
            ",\"ane_shared_rows\":"+to_string(expert_rows-before.expert_rows)+
            ",\"ane_wall_ms\":"+to_string(1000*(elapsed-before.elapsed));
    }
};

namespace native {
inline A ane_scale(const A& x,float limit){
    auto plan=make_shared<Plan>(vector<Dispatch>{
        program::ane_scale(x.shape(0))
    },initializer_list<size_t>{});
    return A({x.shape(0),1},gbr::float32,plan,{x,A(limit),A(x.shape(1))});
}

inline vector<_Float16> ane_weights(const Weights& w,initializer_list<string> keys){
    vector<_Float16> dense;
    for(auto& key:keys){
        auto [group,bits]=w.formats.at(key);
        auto& q=w.at(key+".weight");
        auto scale=w.at(key+".scales").data<_Float16>();
        auto bias=w.at(key+".biases").data<_Float16>();
        auto packed=q.data<uint8_t>();
        size_t start=dense.size();
        auto packed_bytes=[&]{return q.nbytes();};
        auto allocate_weights=[&](size_t n){dense.resize(start+n);};
        auto group_scale=[&](unsigned i){return float(scale[i]);};
        auto group_bias=[&](unsigned i){return float(bias[i]);};
        auto byte_at=[&](unsigned i){return packed[i];};
        auto store_weight=[&](unsigned i,uint16_t bits){dense[start+i]=bit_cast<_Float16>(bits);};
#include "rattle/ane_unpack.inc"
    }
    return dense;
}
}

struct DraftProjection {
    static constexpr int tile=rattle::model::ane_tile,short_tile=rattle::model::ane_short_tile;
    static constexpr int width=rattle::model::hidden;
    static constexpr auto name=rattle::model::draft_embedding;
    shared_ptr<ane::AneLinearModel> program,short_program;
    bool prompt_only;
    AneUsage usage;
    double relative_error=0;
    shared_ptr<ane::AneLinearModel> expert;
    float scale_limit=0;

    A project_shared(const Weights& w,const A& x,const A& routed){
        bool ready=bool(expert);
        vector<_Float16> weight;
        auto key=[](unsigned i){return string(rattle::model::shared_mlp)+rattle::model::shared_names[i];};
        auto valid_format=[&](unsigned i,int group,int bits){return w.formats.at(key(i))==pair{group,bits};};
        auto invalid_format=[]{throw runtime_error("Expected group-128 Q8 shared expert");};
        auto prepare_weights=[&](unsigned left,unsigned right){weight=native::ane_weights(w,{key(left),key(right)});};
        auto compute_limit=[&]{
            size_t count=weight.size();
            auto weight_at=[&](unsigned i){return float(weight[i]);};
            auto set_limit=[&](double value){scale_limit=float(value);};
#include "rattle/ane_limit.inc"
        };
        auto compile_shared=[&](int rows){expert=ane::ane_compile_fp16_linear(weight,width,rows);};
#include "rattle/ane_shared.inc"
        auto scale=native::ane_scale(x,scale_limit);
        usage.expert_rows+=x.shape(0);
        return expert->project_shared(x,scale,routed);
    }

    A run(const A& x,AneUsage& stats,bool prompt) const {
        auto begin=Clock::now();
        int n=x.shape(0);
        optional<A> result;
        const _Float16* src=nullptr;
        _Float16* dst=nullptr;
        auto events_ready=[]{return ane::ane_fw_events_available();};
        auto project_tiles=[&](unsigned count){
            result=program->project_tiles(x);
            gbr::eval(*result);
            if(program->has_error()) throw runtime_error("ANE tile evaluation failed");
            stats.calls+=count;
            stats.prompt+=n;
        };
        auto prepare_rows=[&]{
            gbr::eval(x);
            if(x.shape()!=gbr::Shape{n,width} || x.dtype()!=gbr::float16 || !x.flags().row_contiguous)
                throw invalid_argument("Expected dense ANE projection rows");
            src=x.data<_Float16>();
            auto storage=gbr::allocator::malloc(x.nbytes());
            dst=static_cast<_Float16*>(storage.buffer().raw_ptr());
            result.emplace(std::move(storage),x.shape(),gbr::float16);
        };
        auto project_rows=[&](size_t i,int count,bool small){
            const auto& model=small?short_program:program;
            model->project_rows(src+i*width,dst+i*width,count);
            stats.calls++;
            (prompt?stats.prompt:stats.decode)+=count;
        };
#include "rattle/ane_project.inc"
        stats.elapsed+=seconds(begin);
        return std::move(result.value());
    }
    DraftProjection(const Weights& w,AneMode mode):prompt_only(mode==AneMode::prompt){
        auto weight=native::ane_weights(w,{name});
        program=ane::ane_compile_fp16_linear(weight,width,tile);
        short_program=ane::ane_compile_fp16_linear(weight,width,short_tile);
        // Verify both a full tile and the padded tail before any user request.
        vector<float> input((tile+1)*width);
        for(size_t i=0;i<input.size();i++) input[i]=sin(i*0.017)+cos(i*0.11);
        auto x=A(input.begin(),{tile+1,width},gbr::float16);
        AneUsage probe;
        auto actual=run(x,probe,true);
        if(ane::ane_fw_events_available()){
            vector<float> repeated(5*tile*width);
            for(size_t i=0;i<repeated.size();i++) repeated[i]=input[i%input.size()];
            auto tiles=A(repeated.begin(),{5*tile,width},gbr::float16);
            auto parallel=run(tiles,probe,true);
            auto serial=run(tiles,probe,false);
            if(memcmp(parallel.data<char>(),serial.data<char>(),parallel.nbytes()))
                throw runtime_error("ANE tile rollover mismatch");
        }
        auto target=w.linear(name,x);
        gbr::eval(target);
        auto reference=target.data<_Float16>(),output=actual.data<_Float16>();
        double error=0,energy=0;
        for(size_t i=0;i<target.size();i++){
            float v=reference[i],delta=float(output[i])-v;
            error+=delta*delta;
            energy+=v*v;
        }
        relative_error=sqrt(error/energy);
        if(!isfinite(relative_error) || relative_error>0.01)
            throw runtime_error("ANE MTP projection failed numerical check");
        cerr<<"ANE MTP projection ready, relative L2 "<<relative_error<<endl;
    }
};
