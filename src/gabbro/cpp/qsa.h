#pragma once
#include "attention_ops.h"
#include "top_mask.h"

// FP32 QSA scores are nonnegative. Walk four bytes from high to low to
// find the cutoff, then order just the selected 512 entries.
inline const string radix_body=R"metal(
        threadgroup atomic_uint histogram[256];
        threadgroup uint cutoff,needed;
        threadgroup uint2 counts[8];
        if(lane==0){cutoff=0;needed=512;}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint mask=0;
        for(int shift=24;shift>=0;shift-=8){
            atomic_store_explicit(&histogram[lane],0u,memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for(uint j=lane;j<valid;j+=256){
                uint bits=as_type<uint>(abs(base[j]));
                if((bits&mask)==cutoff)
                    atomic_fetch_add_explicit(&histogram[(bits>>shift)&255],1u,memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint n=atomic_load_explicit(&histogram[255-lane],memory_order_relaxed);
            uint before=simd_prefix_exclusive_sum(n);
            if(lane%32==31) counts[lane/32]=uint2(before+n,0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for(uint i=0;i<lane/32;i++) before+=counts[i].x;
            uint rank=needed;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(before<rank && rank<=before+n){
                cutoff|=(255-lane)<<shift;
                needed=rank-before;
            }
            mask|=255u<<shift;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // Later equal-score blocks win ties. Compact in reverse and write
        // backwards so stable sorting retains increasing index within ties.
        uint2 scanned=0;
        for(uint step=0;step<valid;step+=256){
            uint j=valid-1-step-lane;
            uint bits=j<valid?as_type<uint>(abs(base[j])):0;
            uint2 hit=uint2(j<valid && bits>cutoff,j<valid && bits==cutoff);
            uint2 pos=uint2(simd_prefix_exclusive_sum(hit.x),simd_prefix_exclusive_sum(hit.y));
            if(lane%32==31) counts[lane/32]=pos+hit;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint2 next=scanned;
            for(uint i=0;i<8;i++){
                if(i<lane/32) pos+=counts[i];
                next+=counts[i];
            }
            pos+=scanned;
            if(hit.x) EMIT(511-pos.x,j);
            if(hit.y && pos.y<needed) EMIT(needed-1-pos.y,j);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            scanned=next;
        }
    )metal";
// Top entries are distinct complete blocks. The causal tail is disjoint.
inline const string mask_body=R"metal(
        uint row=threadgroup_position_in_grid.y,lane=thread_index_in_threadgroup;
        uint end=uint(start)+row+1;
        auto out=mask+row*uint(stride);
        if(end<2048){
            for(uint i=lane;i<uint(stride);i+=512) out[i]=i<end;
            return;
        }
        for(uint i=lane;i<uint(stride);i+=512) out[i]=false;
        threadgroup_barrier(mem_flags::mem_device);
        uint base=indices[row*512+lane]*4;
        for(uint i=0;i<4;i++) out[base+i]=true;
        if(lane<end%4) out[end-1-lane]=true;
    )metal";
namespace native {
inline Library& qsa_library(){
    static Library lib(R"msl(
        #include <metal_stdlib>
        using namespace metal;
        kernel void choose_blocks(device const float* scores,device const int& start,
            device const uint& capacity,device uint* selected,uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
            uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]){
            uint stride=capacity/4;
        uint row=threadgroup_position_in_grid.y, lane=thread_index_in_threadgroup;
        uint valid=(uint(start)+row+1)/4;
        if(valid<512){
            selected[row*512+lane]=lane;
            selected[row*512+lane+256]=lane+256;
            return;
        }
        auto base=scores+row*uint(stride);
        #define EMIT(slot,id) selected[row*512+(slot)]=(id)
        )msl"+radix_body+R"msl(
        #undef EMIT
        }
        kernel void local_topk(device const float* scores,device const uint& start,device const uint& capacity,
            device const uint& tile,device float* candidates,device uint* ids,
            uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]],
            uint2 grid [[threadgroups_per_grid]]){
            uint first=group.x*tile,end=(start+group.y+1)/4;
            if(first>=end) return;
            uint valid=min(end-first,tile),dst=(group.y*grid.x+group.x)*512;
            auto base=scores+group.y*(capacity/4)+first;
            // Equal scores retain their index order within and across tiles.
            #define EMIT(slot,id) {candidates[dst+(slot)]=base[id];ids[dst+(slot)]=first+(id);}
            if(valid<=512){
                for(uint i=lane;i<valid;i+=256) EMIT(i,i);
                return;
            }
        )msl"+radix_body+R"msl(
        #undef EMIT
        }
        kernel void merge_topk(device const float* candidates,device const uint* ids,
            device const uint& start,device const uint& capacity,device const uint& tile,
            device uint* selected,uint row [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
            uint end=(start+row+1)/4;
            uint valid=end/tile*512+min(end%tile,512u);
            uint offset=row*((capacity/4+tile-1)/tile)*512;
            auto base=candidates+offset;
            #define EMIT(slot,id) selected[row*512+(slot)]=ids[offset+(id)]
        )msl"+radix_body+R"msl(
        #undef EMIT
        }
        kernel void causal_mask(device const uint* indices,device const int& start,
            device const uint& stride,device bool* mask,uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
            uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]){
        )msl"+mask_body+R"msl(
        }
        kernel void partition_index(device const uint* selected,device const uint& start,
            device const uint& buckets,device const uint& words,device uint* index,
            uint row [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
            threadgroup atomic_uint bits[2048],counts[4];
            if(lane<4) atomic_store_explicit(counts+lane,0u,memory_order_relaxed);
            uint size=buckets*words,end=start+row+1;
            for(uint i=lane;i<size;i+=256) atomic_store_explicit(bits+i,0u,memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for(uint i=lane;i<512+uint(end%4!=0);i+=256){
                uint block=i==512?end/4:selected[row*512+i];
                uint rank=block/buckets;
                uint at=(block%buckets)*words+rank/32;
                atomic_fetch_or_explicit(bits+at,1u<<(rank%32),memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto dst=index+row*(buckets+257);
            uint load=0,queue=0,slot=0;
            if(lane<buckets){
                for(uint i=lane*words;i<(lane+1)*words;i++){
                    uint value=atomic_load_explicit(bits+i,memory_order_relaxed);
                    load+=popcount(value);
                }
                queue=load*buckets>512?0:(load?1:2);
                slot=atomic_fetch_add_explicit(counts+queue,1u,memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(lane<buckets){
                for(uint i=0;i<queue;i++) slot+=atomic_load_explicit(counts+i,memory_order_relaxed);
                uint first=atomic_fetch_add_explicit(counts+3,load,memory_order_relaxed);
                // One 16-bit block addresses four consecutive KV rows, up to 256K.
                dst[slot]=lane|(first<<8)|(load<<18);
                auto ids=reinterpret_cast<device ushort*>(dst+buckets)+first;
                for(uint w=0;w<words;w++){
                    uint active=atomic_load_explicit(bits+lane*words+w,memory_order_relaxed);
                    for(;active;active&=active-1)
                        *ids++=ushort(lane+buckets*(32*w+ctz(active)));
                }
            }
        }
        kernel void order_blocks(device const float* score,device const uint& stride,
            device const uint* selected,device uint* ordered,
            uint lane [[thread_index_in_threadgroup]],uint row [[threadgroup_position_in_grid]]){
            threadgroup uint2 items[512];

            for(uint i=lane;i<512;i+=256){
                uint id=selected[row*512+i];
                items[i]=uint2(as_type<uint>(abs(score[row*stride+id])),id);
            }
            for(uint width=2;width<=512;width*=2){
                for(uint gap=width/2;gap;gap/=2){
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint i=2*lane-(lane&(gap-1)),j=i+gap;
                    uint2 a=items[i],b=items[j];
                    bool greater=a.x>b.x || (a.x==b.x && a.y>b.y);
                    if(greater!=bool(i&width)){
                        items[i]=b;
                        items[j]=a;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for(uint i=lane;i<512;i+=256) ordered[row*512+i]=items[i].y;
        }
    )msl"+top_mask_source);
    return lib;
}

inline A top_blocks(const A& score,int offset,bool ordered){
    static auto choose=qsa_library().pipeline("choose_blocks"),sort=qsa_library().pipeline("order_blocks");
    int n=score.shape(0);
    auto pick=make_shared<Plan>(vector<Dispatch>{
        {choose,{1,size_t(n),1},{256,1,1},{in(0),in(1),in(2),out(0)}}
    },initializer_list<size_t>{});
    A ids({n,512},gbr::uint32,pick,{score,A(offset),A(offset+n)});
    if(!ordered) return ids;
    auto order=make_shared<Plan>(vector<Dispatch>{
        {sort,{size_t(n),1,1},{256,1,1},{in(0),in(1),in(2),out(0)}}
    },initializer_list<size_t>{});
    return A(ids.shape(),gbr::uint32,order,{score,A(score.shape(1)),ids});
}

inline A block_mask(const A& top,int offset){
    static auto mask=qsa_library().pipeline("causal_mask");
    int n=top.shape(0);
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {mask,{1,size_t(n),1},{512,1,1},{in(0),in(1),in(2),out(0)}}
    },initializer_list<size_t>{});
    return A({1,1,n,offset+n},gbr::bool_,plan,{gbr::contiguous(top),A(offset),A(offset+n)});
}

struct IndexWrite final:gbr::Primitive {
    IndexWrite():Primitive(gbr::default_stream(gbr::Device::gpu)){}
    const char* name() const override{return "QsaIndexWrite";}
    void eval_cpu(const vector<A>&,vector<A>&) override{throw runtime_error("QSA requires Metal");}
    void eval_gpu(const vector<A>& x,vector<A>& y) override{
        static auto kernel=Library(R"msl(
        #include <metal_stdlib>
        using namespace metal;
        kernel void append_index(device const half* old,device const half* rows,device half* dst,
            device const uint& start,constant uint& count,constant uint& stride,constant uint& reuse,constant uint& capacity,
            device const float* scale,device const float* freq,constant uint& transform,
            uint group [[threadgroup_position_in_grid]],uint col [[thread_index_in_threadgroup]]){
            threadgroup half pooled[128];
            uint first=start/4,end=start+count;
            uint block=reuse?first+group:group;
            if(block<first){
                dst[(8+block)*128+col]=old[(8+block)*128+col];
                return;
            }
            if(block<end/4){
                float total=0;
                for(uint t=4*block;t<4*block+4;t++)
                    total+=float(t<start?old[(t%8)*128+col]:rows[(t-start)*stride+col]);
                half mean=half(total*0.25f);
                if(transform){
                    pooled[col]=mean;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if(col<32){
                        float sum=0;
                        half values[4];
                        for(uint i=0;i<4;i++){
                            values[i]=pooled[4*col+i];
                            float v=values[i];
                            sum+=v*v;
                        }
                        float inv=precise::rsqrt(simd_sum(sum)/128.f+1e-6f);
                        for(uint i=0;i<4;i++)
                            pooled[4*col+i]=half((float(values[i])*inv)*scale[4*col+i]);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    mean=pooled[col];
                    if(col<64){
                        uint j=col%32;
                        float angle=float(4*block)*freq[j],c=metal::cos(angle),s=metal::sin(angle);
                        float l=pooled[j],r=pooled[j+32];
                        mean=half(col<32?l*c-r*s:r*c+l*s);
                    }
                }
                dst[(8+block)*128+col]=mean;
            }else if(!reuse && block<capacity){
                dst[(8+block)*128+col]=0;
            }
            // Only the first new block needs the previous tail. Its owner
            // also updates the ring, after consuming any rejected rows.
            if(block==first){
                for(uint i=0;i<8;i++){
                    uint t=end-1-((end-1-i)%8);
                    dst[i*128+col]=t>=end?half(0):(t<start?old[i*128+col]:rows[(t-start)*stride+col]);
                }
            }
        })msl").pipeline("append_index");
        auto& dst=y[0];
        auto& old=x[0];
        bool reuse=old.shape()==dst.shape() && old.is_donatable();
        if(reuse) dst.copy_shared_buffer(old);
        else dst.set_data(gbr::allocator::malloc(dst.nbytes()));
        auto& e=gbr::metal::get_command_encoder(stream());
        e.set_compute_pipeline_state(kernel.get());
        e.set_input_array(old,0);
        e.set_input_array(x[1],1);
        e.set_output_array(dst,2);
        e.set_input_array(x[2],3);
        int n=x[1].shape(0);
        e.set_bytes(n,4);
        e.set_bytes(int(x[1].strides(0)),5);
        e.set_bytes(int(reuse),6);
        e.set_bytes(int(dst.shape(0)-8),7);
        e.set_input_array(x.size()==5?x[3]:x[2],8);
        e.set_input_array(x.size()==5?x[4]:x[2],9);
        e.set_bytes(int(x.size()==5),10);
        e.dispatch_threadgroups({size_t(reuse?(n+3)/4+1:dst.shape(0)-7),1,1},{128,1,1});
    }
};

// Eight raw rows cover a partial block plus rollback of a four-row window.
inline A append_index(const optional<A>& previous,const A& rows,const A& start,int capacity,const A* scale=nullptr){
    static auto op=make_shared<IndexWrite>();
    vector<A> inputs{previous?*previous:A(0),rows,start};
    if(scale) inputs.insert(inputs.end(),{*scale,rope_frequencies()});
    return A({8+capacity/4,128},gbr::float16,op,std::move(inputs));
}

inline A pool_keys(const A& rows){
    static auto kernel=Library(R"msl(
    #include <metal_stdlib>
    using namespace metal;
    kernel void pool_keys(device const half* x,device half* keys,
        uint block [[threadgroup_position_in_grid]],uint column [[thread_index_in_threadgroup]]){
        float total=0;
        for(uint i=0;i<4;i++) total+=float(x[(block*4+i)*128+column]);
        keys[block*128+column]=half(total*0.25f);
    })msl").pipeline("pool_keys");
    int blocks=rows.shape(0)/4;
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{size_t(blocks),1,1},{128,1,1},{in(0),out(0)}}
    },initializer_list<size_t>{});
    return A({blocks,128},gbr::float16,plan,{rows});
}

inline A prompt_score(const A& query,const A& keys){
    static auto kernel=Library(R"msl(
    #include <metal_stdlib>
    #include <metal_simdgroup_matrix>
    using namespace metal;
    kernel void prompt_score(device const half* q,device const half* keys,
        device const int& blocks,device const int& rows,device float* scores,
        uint3 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
        uint r=(lane&16)/4+((lane>>1)&3),c=((lane>>1)&4)+2*(lane&1);
        uint row=group.y*8+r,col=group.x*8+c;
        float sum[2]={};
        for(uint h=0;h<4;h++){
            auto acc=make_filled_simdgroup_matrix<float,8,8>(0.f);
            for(uint k=0;k<128;k+=8){
                simdgroup_float8x8 a,b;
                for(uint i=0;i<2;i++){
                    a.thread_elements()[i]=row<rows?float(q[(h*rows+row)*128+k+c+i]):0.f;
                    b.thread_elements()[i]=col+i<blocks?float(keys[(col+i)*128+k+r]):0.f;
                }
                simdgroup_multiply_accumulate(acc,a,b,acc);
            }
            for(uint i=0;i<2;i++) sum[i]+=max(0.f,acc.thread_elements()[i]);
        }
        for(uint i=0;i<2;i++) if(row<rows && col+i<blocks)
            scores[row*blocks+col+i]=sum[i]/sqrt(128.f);
    })msl").pipeline("prompt_score");
    int n=query.shape(2),blocks=keys.shape(2);
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{size_t((blocks+7)/8),size_t((n+7)/8),1},{32,1,1},{in(0),in(1),in(2),in(3),out(0)}}
    },initializer_list<size_t>{});
    return A({n,blocks},gbr::float32,plan,{query,keys,A(blocks),A(n)});
}

inline A score(const A& query,const A& keys){
    if(query.shape(2)>4) return prompt_score(query,keys);
    static auto kernel=Library(R"msl(
    #include <metal_stdlib>
    #include <metal_simdgroup_matrix>
    using namespace metal;
    kernel void index_score(device const half* q,device const half* keys,
        device const int& blocks,device const int& rows,device float* scores,
        uint3 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
        threadgroup float dot[128];
        uint r=(lane&16)/4+((lane>>1)&3),c=((lane>>1)&4)+2*(lane&1);
        uint start=group.x*8;
        for(uint base=0;base<4*rows;base+=8){
            auto acc=make_filled_simdgroup_matrix<float,8,8>(0.f);
            for(uint k=0;k<128;k+=8){
                simdgroup_float8x8 a,b;
                for(uint i=0;i<2;i++){
                    a.thread_elements()[i]=base+r<4*rows?float(q[(base+r)*128+k+c+i]):0.f;
                    uint col=start+c+i;
                    b.thread_elements()[i]=col<blocks?float(keys[col*128+k+r]):0.f;
                }
                simdgroup_multiply_accumulate(acc,a,b,acc);
            }
            simdgroup_store(acc,dot+base*8,8);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint row=lane/8,col=start+lane%8;
        if(row<rows && col<blocks){
            float sum=0;
            for(uint h=0;h<4;h++) sum+=max(0.f,dot[(h*rows+row)*8+lane%8]);
            scores[row*blocks+col]=sum/sqrt(128.f);
        }
    })msl").pipeline("index_score");
    int n=query.shape(2),blocks=keys.shape(2);
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{size_t((blocks+7)/8),1,1},{32,1,1},{in(0),in(1),in(2),in(3),out(0)}}
    },initializer_list<size_t>{});
    return A({n,blocks},gbr::float32,plan,{query,keys,A(blocks),A(n)});
}

// Four adjacent softmax partitions share the same sorted four-token blocks.
inline A partition_index(const A& score,const A& start,int capacity,int parts){
    int n=score.shape(0),buckets=parts/4,words=(capacity+32*parts-1)/(32*parts);
    if(capacity>262144 || buckets>256 || buckets*words>2048) throw length_error("QSA partition index exceeds 256K");
    constexpr int tile=4096;
    size_t tiles=(capacity/4+tile-1)/tile,rows=n;
    static thread_local map<pair<int,size_t>,shared_ptr<Plan>> plans;
    auto& plan=plans[{n,tiles}];
    if(!plan){
        auto& lib=qsa_library();
        vector<Dispatch> steps;
        size_t bytes=rows*512*sizeof(uint32_t);
        vector<size_t> offsets{0};
        if(tiles>1){
            offsets.insert(offsets.end(),{bytes,bytes*(1+tiles)});
            bytes*=1+2*tiles;
            steps.push_back({lib.pipeline("local_topk"),{tiles,rows,1},{256,1,1},{in(0),in(1),in(2),in(5),tmp(1),tmp(2)}});
            steps.push_back({lib.pipeline("merge_topk"),{rows,1,1},{256,1,1},{tmp(1),tmp(2),in(1),in(2),in(5),tmp(0)}});
        }else{
            steps.push_back({lib.pipeline("choose_blocks"),{1,rows,1},{256,1,1},{in(0),in(1),in(2),tmp(0)}});
        }
        steps.push_back({lib.pipeline("partition_index"),{rows,1,1},{256,1,1},{tmp(0),in(1),in(3),in(4),out(0)}});
        plan=make_shared<Plan>(std::move(steps),std::move(offsets),bytes);
    }
    // 512 winners and at most one causal tail, two ushort IDs per word.
    return A({n,buckets+257},gbr::uint32,plan,{score,start,A(capacity),A(buckets),A(words),A(tile)});
}

inline shared_ptr<Plan> top_mask_plan(int n){
    static auto kernel=qsa_library().pipeline("top_mask");
    static thread_local map<int,shared_ptr<Plan>> plans;
    auto& plan=plans[n];
    if(!plan){
        if(kernel->threadExecutionWidth()!=32 || kernel->maxTotalThreadsPerThreadgroup()<256)
            throw runtime_error("Unsupported QSA threadgroup layout");
        plan=make_shared<Plan>(vector<Dispatch>{
            {kernel,{1,size_t(n),1},{256,1,1},{in(0),in(1),in(2),in(3),out(0)}}
        },initializer_list<size_t>{});
    }
    return plan;
}

inline A sparse_mask(const A& score,const A& offset,int capacity){
    int n=score.shape(0);
    return A({1,1,n,capacity},gbr::bool_,top_mask_plan(n),
             {score,offset,A(capacity),A({score.shape(1),1},gbr::uint32)});
}
}
