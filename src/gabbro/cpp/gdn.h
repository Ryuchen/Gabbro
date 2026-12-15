#pragma once
#include "base.h"

// FP16 Qwen4 GDN. Each SIMD group owns one head and four channels per lane.
// Adjacent groups share convolution rows (r8) or gated norm heads (h16).
inline vector<A> gdn_inputs(const A& qkv,const A& previous,const A& conv){
    static auto run=mx::fast::metal_kernel("m1_prework_r8",
        {"qkv","previous","conv","length"},{"q","k","v","history"},R"metal(
        uint row=thread_position_in_grid.y;
        uint head=thread_position_in_grid.z;
        uint lane=thread_position_in_threadgroup.x;
        uint column=head*128+lane*4;
        half x[4];
        half partial=0;
        for(uint i=0;i<4;i++){
            uint c=column+i;
            float acc=0;
            for(uint j=0;j<4;j++){
                uint t=row+j;
                half input=t<3?previous[t*8192+c]:qkv[(t-3)*8192+c];
                acc+=float(input)*float(conv[c*4+j]);
            }
            half val=half(acc);
            float e=1.f/(1.f+metal::precise::exp(abs(float(val))));
            x[i]=val*half(val<0?e:1.f-e);
            half square=half(float(x[i])*float(x[i]));
            partial=half(float(partial)+float(square));
            if(row==0 && length<3){
                for(int t=0;t<3-length;t++) history[t*8192+c]=previous[(t+length)*8192+c];
            }
            if(row+3>=uint(length)) history[(row+3-length)*8192+c]=qkv[row*8192+c];
        }
        if(head<32){
            half inv=half(metal::precise::rsqrt(float(half(simd_sum(partial)+half(1.e-6f)))));
            for(uint i=0;i<4;i++){
                uint index=row*2048+(column%2048)+i;
                half normalized=x[i]*inv;
                if(head<16) q[index]=normalized*half(0.08838834764831845f);
                else k[index]=normalized;
            }
        }else{
            for(uint i=0;i<4;i++) v[row*4096+column-4096+i]=x[i];
        }
    )metal");
    int n=qkv.shape(0);
    return run({qkv,previous,conv,A(n)},{{1,n,16,128},{1,n,16,128},{1,n,32,128},{3,8192}},
               vector<mx::Dtype>(4,mx::float16),{32,n,64},{32,min(n,8),1},{},nullopt,false,{});
}

inline A gdn_output(const A& y,const A& z,const A& weight){
    static auto run=mx::fast::metal_kernel("m1_gate_h16",{"y","z","weight"},{"out"},R"metal(
        uint base=(thread_position_in_grid.z*32+thread_position_in_grid.y)*128;
        uint lane=thread_position_in_threadgroup.x;
        float sum=0;
        for(uint i=0;i<4;i++){
            float v=float(y[base+4*lane+i]);
            sum+=v*v;
        }
        float inv=metal::precise::rsqrt(simd_sum(sum)/128.f+1.e-6f);
        for(uint i=0;i<4;i++){
            uint c=lane*4+i;
            half norm=half(float(y[base+c])*inv)*weight[c];
            float gate=float(z[base+c]);
            float e=1.f/(1.f+metal::precise::exp(abs(gate)));
            out[base+c]=half(float(norm)*(gate<0?e:1.f-e));
        }
    )metal");
    return run({y,z,weight},{z.shape()},{mx::float16},{32,32,z.shape(0)},
               {32,16,1},{},nullopt,false,{})[0];
}

// Use the same primitive as single-token decode. A standalone Metal
// recurrence can round differently after MLX has processed a long prompt.
inline vector<A> gdn_verify(const A& q,const A& k,const A& v,const A& decay,
                            const A& beta,A state,vector<A>& checkpoints){
    int n=q.shape(1);
    auto step=[](const A& t,int i){
        auto end=t.shape();
        mx::Shape start(end.size(),0);
        start[1]=i;
        end[1]=i+1;
        return mx::contiguous(mx::slice(t,start,end));
    };
    vector<A> outputs;
    auto g=mx::expand_dims(decay,0),b=mx::expand_dims(beta,0);
    for(int i=0;i<n;i++){
        auto result=mx::fast::gated_delta_update(step(q,i),step(k,i),step(v,i),
                                                step(g,i),step(b,i),state);
        state=result[1];
        outputs.push_back(result[0]);
        if(i+1<n) checkpoints.push_back(state);
    }
    return {mx::concatenate(outputs,1),state};
}

inline A gdn_replay(const vector<A>& tape,int keep);
inline constexpr bool lazy_gdn=GABBRO_TRIAL>=9;

// Specialize MLX's chunk recurrence to one valid row per step. Keep the
// transposed state in registers. Tape saves FP32 innovations, never rounded outputs.
template<bool Tape>
inline vector<A> gdn_transition(const A& q,const A& k,const A& v,const A& decay,
                           const A& beta,A state,vector<A>& checkpoints,const vector<A>* prior){
    int n=q.shape(1),prefix=prior?prior->at(1).shape(1):0;
    static auto run=mx::fast::metal_kernel(Tape?"m1_delta_tape":"m1_delta_paired",
        {"q","k","v","decay","beta","state","prior_keys","prior_records"},{"y","states"},R"metal(
        uint head=thread_position_in_grid.z, col=thread_position_in_grid.y*8;
        uint lane=thread_index_in_simdgroup;
        // Lane coordinates for the two adjacent elements of an 8x8 SIMD tile.
        uint r=((lane/4)&4)+((lane/2)%4), c=((lane/4)&2)*2+(lane%2)*2;
        uint cell=(head*128+col)*128;
        simdgroup_float8x8 h[16];
        for(int j=0;j<16;j++) simdgroup_load(h[j],state+cell+j*8,128,ulong2(0),true);
        // h is transposed. Each lane holds two adjacent value channels for one key.
        for(int t=0;t<PREFIX;t++){
            uint rec=(t*32+head)*129;
            float g=prior_records[rec+128];
            for(int j=0;j<16;j++){
                float key=float(prior_keys[(t*16+head/2)*128+j*8+r]);
                for(int l=0;l<2;l++){
                    float kd=key*prior_records[rec+col+c+l];
                    h[j].thread_elements()[l]=metal::fma(g,h[j].thread_elements()[l],kd);
                }
            }
        }
        for(int t=0;t<STEPS;t++){
            uint base=(t*16+head/2)*128,gate=t*32+head,pos=gate*128+col;
            // Preserve MLX's log-space prefix scan, including its rounding.
            float g=metal::fast::exp(simd_prefix_inclusive_sum(lane?0.f:metal::fast::log(max(float(decay[gate]),1.e-6f))));
            float b=float(beta[gate]);
            auto tmp=make_filled_simdgroup_matrix<float,8>(0.f),qk=tmp;
            simdgroup_float8x8 qt,ktT,delta,out;
            for(int j=0;j<16;j++){
                for(int l=0;l<2;l++){
                    qt.thread_elements()[l]=r==0?float(q[base+j*8+c+l]):0.f;
                    ktT.thread_elements()[l]=c+l==0?float(k[base+j*8+r]):0.f;
                }
                simdgroup_multiply_accumulate(qk,qt,ktT,qk);
                // Rows 0 and 1 share the state tile for the query and key products.
                for(int l=0;l<2;l++)qt.thread_elements()[l]=r==1?float(k[base+j*8+c+l])*b*g:qt.thread_elements()[l]*g;
                simdgroup_multiply_accumulate(tmp,qt,h[j],tmp);
            }
            for(int l=0;l<2;l++){
                float ws=simd_shuffle_xor(tmp.thread_elements()[l],ushort(2));
                delta.thread_elements()[l]=r==0?float(v[pos+c+l])*b-ws:0.f;
            }
            simdgroup_multiply_accumulate(out,qk,delta,tmp);
            if(!r)for(int l=0;l<2;l++)y[pos+c+l]=half(out.thread_elements()[l]);
            if constexpr (TAPE) {
                if((LAZY || t+1<STEPS) && !r){
                    uint record=(LAZY?0:32*128*128)+gate*129;
                    for(int l=0;l<2;l++)states[record+col+c+l]=delta.thread_elements()[l];
                    if(!col && !c) states[record+128]=g;
                }
            }
            if(LAZY && t+1==STEPS) break;
            for(int j=0;j<16;j++){
                for(int l=0;l<2;l++)ktT.thread_elements()[l]=c+l==0?float(k[base+j*8+r]):0.f;
                simdgroup_float8x8 kd;
                simdgroup_multiply(kd,ktT,delta);
                for(int l=0;l<2;l++)h[j].thread_elements()[l]=metal::fma(g,h[j].thread_elements()[l],kd.thread_elements()[l]);
                if(!TAPE || t+1==STEPS)
                    simdgroup_store(h[j],states+(TAPE?0:t*32*128*128)+cell+j*8,128,ulong2(0),true);
            }
        }
    )metal");
    constexpr int cells=32*128*128;
    constexpr bool lazy=Tape && lazy_gdn;
    auto shape=Tape?mx::Shape{lazy?n*32*129:cells+(n-1)*32*129}:mx::Shape{n,32,128,128};
    auto out=run({q,k,v,decay,beta,state,prior?prior->at(1):k,prior?prior->at(2):decay},{v.shape(),shape},
        {mx::float16,mx::float32},{32,16,32},{32,4,1},{{"STEPS",n},{"PREFIX",prefix},{"TAPE",int(Tape)},{"LAZY",int(lazy)}},nullopt,false,{});
    if constexpr(Tape){
        if(prior){
            checkpoints={state,mx::concatenate({prior->at(1),k},1),mx::concatenate({prior->at(2),out[1]},0)};
            return {out[0],gdn_replay(checkpoints,prefix+n)};
        }
        checkpoints={state,k,out[1]};
        if constexpr(lazy) return {out[0],gdn_replay(checkpoints,n)};
        return {out[0],mx::reshape(mx::slice(out[1],{0},{cells}),state.shape())};
    }
    auto states=mx::split(out[1],n,0);
    checkpoints.assign(states.begin(),states.end()-1);
    return {out[0],states.back()};
}

template<bool Tape>
inline vector<A> gdn_window(const A& q,const A& k,const A& v,const A& decay,
                           const A& beta,A state,vector<A>& checkpoints){
    return gdn_transition<Tape>(q,k,v,decay,beta,state,checkpoints,nullptr);
}

// MLX 0.32.5 can select a different recurrence when the first call is
// short. Check the active arithmetic once, after prefill, on isolated data.
inline constexpr auto gdn_steps=gdn_window<false>;

inline const string gdn_replay_body=R"metal(
        uint head=i/(128*128), row=(i/128)%128, col=i%128;
        float value=initial[i];
        for(uint t=0;t<keep;t++){
            uint base=(LAZY?0:32*128*128)+(t*32+head)*129;
            float kd=float(keys[(t*16+head/2)*128+col])*records[base+row];
            value=metal::fma(records[base+128],value,kd);
        }
        result[i]=value;
)metal";

inline const string draft_prefix=R"metal(
            uint keep=1;
            while(keep<STEPS && predictions[keep-1]==draft[keep]) ++keep;
)metal";

inline const string gdn_restore=R"metal(
        if(i<3*8192) conv[i]=window[keep*8192+i];
        keep+=PREFIX;
    )metal"+gdn_replay_body;

inline vector<A> gdn_verify_commit(const vector<A>& tape,const A& window,
                                   const A& predictions,const A& draft){
    static auto verify=mx::fast::metal_kernel("m1_verify_commit",
        {"initial","keys","records","window","predictions","draft"},{"result","conv","decision"},
        draft_prefix+R"metal(
        uint i=thread_position_in_grid.x;
        if(!i) decision[0]=keep;
        // Scratch outputs are discarded without reading them on full acceptance.
        if(keep==STEPS) return;
    )metal"+gdn_restore);
    int n=draft.shape(0);
    return verify({tape[0],tape[1],tape[2],window,predictions,draft},
        {tape[0].shape(),{3,8192},{1}},{mx::float32,mx::float16,mx::uint32},
        {32*128*128,1,1},{256,1,1},{{"STEPS",n},{"PREFIX",tape[1].shape(1)-n},{"LAZY",int(lazy_gdn)}},nullopt,false,{});
}

inline vector<A> gdn_restore_commit(const vector<A>& tape,const A& window,const A& decision){
    static auto restore=mx::fast::metal_kernel("m1_restore_commit",
        {"initial","keys","records","window","decision"},{"result","conv"},R"metal(
        uint i=thread_position_in_grid.x;
        uint keep=decision[0];
        if(keep==STEPS) return;
    )metal"+gdn_restore);
    int steps=window.shape(0)-3;
    return restore({tape[0],tape[1],tape[2],window,decision},
        {tape[0].shape(),{3,8192}},{mx::float32,mx::float16},
        {32*128*128,1,1},{256,1,1},{{"STEPS",steps},{"PREFIX",tape[1].shape(1)-steps},{"LAZY",int(lazy_gdn)}},nullopt,false,{});
}

inline A gdn_commit(const vector<A>& tape,const A& decision){
    static auto run=mx::fast::metal_kernel("m1_replay",
        {"initial","keys","records","decision"},{"result"},R"metal(
        uint i=thread_position_in_grid.x;
        uint keep=decision[0];
        if(!LAZY && keep==STEPS){
            result[i]=records[i];
            return;
        }
    )metal"+gdn_replay_body);
    return run({tape[0],tape[1],tape[2],decision},{tape[0].shape()},{mx::float32},{32*128*128,1,1},{256,1,1},
               {{"STEPS",tape[1].shape(1)},{"LAZY",int(lazy_gdn)}},nullopt,false,{})[0];
}

inline A gdn_replay(const vector<A>& tape,int keep){
    return gdn_commit(tape,mx::reshape(A(uint32_t(keep)),{1}));
}

inline bool gdn_steps_compatible(){
    static const bool compatible=[](){
        auto q=mx::full({1,2,16,128},halfval(.071f));
        auto k=mx::full(q.shape(),halfval(-.043f));
        auto v=mx::full({1,2,32,128},halfval(.37f));
        auto g=mx::reshape(mx::arange(1,65,mx::float32)/A(65.f),{2,32});
        auto b=mx::full(g.shape(),halfval(.63f));
        auto h=mx::full({1,32,128,128},A(.29f));
        vector<A> a,c;
        auto ref=gdn_verify(q,k,v,g,b,h,a);
        auto fused=gdn_steps(q,k,v,g,b,h,c);
        return mx::array_equal(ref[0],fused[0]).item<bool>() &&
               mx::array_equal(a[0],c[0]).item<bool>() &&
               mx::array_equal(ref[1],fused[1]).item<bool>();
    }();
    return compatible;
}
