#pragma once
#include "weights.h"
#include "ane/ane_hybrid.h"

namespace ane = omlx::quant_matmul;

enum class AneMode {off,prompt,on};

struct AneUsage {
    int64_t calls=0,prompt=0,decode=0,expert_rows=0;
    double elapsed=0;
    string fields(const AneUsage& before) const {
        return "\"ane_calls\":"+to_string(calls-before.calls)+
            ",\"ane_prompt_rows\":"+to_string(prompt-before.prompt)+
            ",\"ane_decode_rows\":"+to_string(decode-before.decode)+
            ",\"ane_shared_rows\":"+to_string(expert_rows-before.expert_rows)+
            ",\"ane_wall_ms\":"+to_string(1000*(elapsed-before.elapsed));
    }
};

struct DraftProjection {
    static constexpr int tile=128;
    static constexpr auto name="mtp.fc_embedding";
    shared_ptr<ane::AneLinearModel> program,short_program;
    bool prompt_only;
    AneUsage usage;
    double relative_error=0;
    shared_ptr<ane::AneLinearModel> expert;
    float scale_limit=0;

    A project_shared(const Weights& w,const A& x,const A& routed){
        if(!expert){
            const string p="mtp.layers.0.mlp.shared_expert.";
            for(auto key:{"gate_proj","up_proj"}){
                if(w.formats.at(p+key)!=make_pair(128,8))
                    throw runtime_error("Expected group-128 Q8 shared expert");
            }
            auto pack=[&](string suffix){
                return mx::concatenate({w.at(p+"gate_proj"+suffix),w.at(p+"up_proj"+suffix)},0);
            };
            auto weight=mx::contiguous(fp32(fp16(mx::dequantize(
                pack(".weight"),pack(".scales"),pack(".biases"),128,8))));
            auto norm=mx::sqrt(mx::sum(mx::square(weight),1));
            scale_limit=32752.f/max(1.f,mx::max(norm).item<float>());
            expert=ane::ane_compile_fp16_linear(weight,512);
        }
        auto norm=mx::sqrt(mx::sum(mx::square(fp32(x)),1,true));
        auto exponent=mx::floor(mx::log2(A(scale_limit)/mx::maximum(norm,A(1.e-8f))));
        auto scale=mx::power(A(2.f),mx::clip(exponent,A(-24.f),A(15.f)));
        usage.expert_rows+=x.shape(0);
        return expert->project_shared(x,scale,routed);
    }

    A run(const A& x,AneUsage& stats,bool prompt) const {
        auto begin=Clock::now();
        int n=x.shape(0);
        if(prompt && n>=tile && n%tile==0 && ane::ane_fw_events_available()){
            auto y=program->project_tiles(x);
            mx::eval(y);
            if(program->has_error()) throw runtime_error("ANE tile evaluation failed");
            stats.calls+=n/tile;
            stats.prompt+=n;
            stats.elapsed+=seconds(begin);
            return y;
        }
        auto dense=mx::contiguous(x);
        mx::eval(dense);
        const auto* src=dense.data<mx::float16_t>();
        vector<mx::float16_t> result(n*2048);
        for(int i=0;i<n;i+=tile){
            int count=min(tile,n-i);
            const auto& model=count<=32?short_program:program;
            model->project_rows(src+i*2048,result.data()+i*2048,count);
            stats.calls++;
            (prompt?stats.prompt:stats.decode)+=count;
        }
        stats.elapsed+=seconds(begin);
        return A(result.begin(),{n,2048},mx::float16);
    }
    DraftProjection(const Weights& w,AneMode mode):prompt_only(mode==AneMode::prompt){
        auto [group,bits]=w.formats.at(name);
        string p=name;
        auto weight=mx::contiguous(fp32(mx::dequantize(w.at(p+".weight"),w.at(p+".scales"),
                                                      w.at(p+".biases"),group,bits)));
        mx::eval(weight);
        if(weight.shape()!=mx::Shape{2048,2048}) throw runtime_error("Unexpected MTP projection");
        program=ane::ane_compile_fp16_linear(weight,tile);
        short_program=ane::ane_compile_fp16_linear(weight,32);
        // Verify both a full tile and the padded tail before any user request.
        vector<float> input((tile+1)*2048);
        for(size_t i=0;i<input.size();i++) input[i]=sin(i*0.017)+cos(i*0.11);
        auto x=fp16(A(input.begin(),{tile+1,2048},mx::float32));
        AneUsage probe;
        auto actual=fp32(run(x,probe,true));
        if(ane::ane_fw_events_available()){
            auto full=mx::concatenate({x,x,x,x,x},0);
            auto tiles=mx::slice(full,{0,0},{5*tile,2048});
            auto parallel=run(tiles,probe,true);
            auto serial=run(tiles,probe,false);
            if(!mx::array_equal(parallel,serial).item<bool>())
                throw runtime_error("ANE tile rollover mismatch");
        }
        auto target=fp32(w.linear(name,x));
        relative_error=sqrt((mx::sum(mx::square(actual-target))/mx::sum(mx::square(target))).item<float>());
        if(!isfinite(relative_error) || relative_error>0.01)
            throw runtime_error("ANE MTP projection failed numerical check");
        cerr<<"ANE MTP projection ready, relative L2 "<<relative_error<<endl;
    }
};
