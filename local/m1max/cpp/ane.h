#pragma once
#include "weights.h"
#include "ane/ane_hybrid.h"

namespace ane = omlx::quant_matmul;

enum class AneMode {off,prompt,on};

struct AneUsage {
    int64_t calls=0,prompt=0,decode=0;
    double elapsed=0;
    string fields(const AneUsage& before) const {
        return "\"ane_calls\":"+to_string(calls-before.calls)+
            ",\"ane_prompt_rows\":"+to_string(prompt-before.prompt)+
            ",\"ane_decode_rows\":"+to_string(decode-before.decode)+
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
