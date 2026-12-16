#pragma once
#include "weights.h"
#include "ane/ane_hybrid.h"

namespace ane = gabbro::quant_matmul;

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

namespace native {
inline A ane_scale(const A& x,float limit){
    static auto kernel=Library(R"msl(
    #include <metal_stdlib>
    using namespace metal;
    kernel void ane_scale(device const half* x,device const float& limit,device float* scales,
                          uint row [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]]){
        threadgroup float partial[16];
        float sum=0;
        for(uint i=0;i<4;i++){
            float v=x[row*2048+4*t+i];
            sum+=v*v;
        }
        sum=simd_sum(sum);
        if(t%32==0) partial[t/32]=sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(t<32){
            float total=simd_sum(t<16?partial[t]:0.f);
            if(!t){
                float ratio=limit/max(precise::sqrt(total),1.e-8f);
                scales[row]=exp2(clamp(floor(precise::log2(ratio)),-24.f,15.f));
            }
        }
    })msl").pipeline("ane_scale");
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{size_t(x.shape(0)),1,1},{512,1,1},{in(0),in(1),out(0)}}
    },initializer_list<size_t>{});
    return A({x.shape(0),1},gbr::float32,plan,{x,A(limit)});
}

inline vector<_Float16> ane_weights(const Weights& w,initializer_list<string> keys){
    vector<_Float16> dense;
    for(auto& key:keys){
        auto [group,bits]=w.formats.at(key);
        auto& q=w.at(key+".weight");
        auto scale=w.at(key+".scales").data<_Float16>();
        auto bias=w.at(key+".biases").data<_Float16>();
        auto packed=q.data<uint8_t>();
        size_t count=q.nbytes()*8/bits,start=dense.size();
        dense.resize(start+count);
        for(size_t i=0;i<count;i+=group){
            float s=scale[i/group],b=bias[i/group];
            // The affine product and bias round together to FP16.
            for(int j=0;j<group;j++){
                size_t k=i+j;
                int value=bits==4?(packed[k/2]>>((k%2)*4))&15:packed[k];
                dense[start+k]=_Float16(value*s+b);
            }
        }
    }
    return dense;
}
}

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
            auto weight=native::ane_weights(w,{p+"gate_proj",p+"up_proj"});
            double maximum=1;
            for(size_t i=0;i<weight.size();i+=2048){
                double sum=0;
                for(int j=0;j<2048;j++){
                    float v=weight[i+j];
                    sum+=v*v;
                }
                maximum=max(maximum,sum);
            }
            scale_limit=32752.f/sqrtf(float(maximum));
            expert=ane::ane_compile_fp16_linear(weight,2048,512);
        }
        auto scale=native::ane_scale(x,scale_limit);
        usage.expert_rows+=x.shape(0);
        return expert->project_shared(x,scale,routed);
    }

    A run(const A& x,AneUsage& stats,bool prompt) const {
        auto begin=Clock::now();
        int n=x.shape(0);
        if(prompt && n>=tile && n%tile==0 && ane::ane_fw_events_available()){
            auto y=program->project_tiles(x);
            gbr::eval(y);
            if(program->has_error()) throw runtime_error("ANE tile evaluation failed");
            stats.calls+=n/tile;
            stats.prompt+=n;
            stats.elapsed+=seconds(begin);
            return y;
        }
        gbr::eval(x);
        if(x.shape()!=gbr::Shape{n,2048} || x.dtype()!=gbr::float16 || !x.flags().row_contiguous)
            throw invalid_argument("Expected dense ANE projection rows");
        auto src=x.data<_Float16>();
        auto storage=gbr::allocator::malloc(x.nbytes());
        auto result=static_cast<_Float16*>(storage.buffer().raw_ptr());
        for(int i=0;i<n;i+=tile){
            int count=min(tile,n-i);
            const auto& model=count<=32?short_program:program;
            model->project_rows(src+i*2048,result+i*2048,count);
            stats.calls++;
            (prompt?stats.prompt:stats.decode)+=count;
        }
        stats.elapsed+=seconds(begin);
        return A(std::move(storage),x.shape(),gbr::float16);
    }
    DraftProjection(const Weights& w,AneMode mode):prompt_only(mode==AneMode::prompt){
        auto weight=native::ane_weights(w,{name});
        program=ane::ane_compile_fp16_linear(weight,2048,tile);
        short_program=ane::ane_compile_fp16_linear(weight,2048,32);
        // Verify both a full tile and the padded tail before any user request.
        vector<float> input((tile+1)*2048);
        for(size_t i=0;i<input.size();i++) input[i]=sin(i*0.017)+cos(i*0.11);
        auto x=A(input.begin(),{tile+1,2048},gbr::float16);
        AneUsage probe;
        auto actual=run(x,probe,true);
        if(ane::ane_fw_events_available()){
            vector<float> repeated(5*tile*2048);
            for(size_t i=0;i<repeated.size();i++) repeated[i]=input[i%input.size()];
            auto tiles=A(repeated.begin(),{5*tile,2048},gbr::float16);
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
