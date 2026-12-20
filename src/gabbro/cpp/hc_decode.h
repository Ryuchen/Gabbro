// SPDX-License-Identifier: Apache-2.0
// Adapted from oMLX 0.8.6rc2 hc_fused.py and hc_projection.py.
// Modified for native MLX launch arguments and M1 Max decode windows.
#pragma once
#include "weights.h"
#include "metal_plan.h"

#include "affine_rows.h"

namespace hc {
inline const string norm_down=R"msl(
    const uint gy = threadgroup_position_in_grid.y;
    const uint row = threadgroup_position_in_grid.z;
    const uint t = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint s = gy & 3;
    const uint g = gy >> 2;
    constexpr int PER = (H + 255) / 256;
    constexpr int KS = 4;
    constexpr int SLICE = K / KS;
    constexpr int GROUPS = K / GS_D;
    constexpr int GROUPS_I = K / GS_I;
    constexpr int PR = R + HC;
    constexpr int ROWS_TG = 8 * RPS;
    constexpr int NDG = R / ROWS_TG;
    static_assert(HC == 4 && K == 4 * H && R % ROWS_TG == 0, "down K slice ks is stream ks");
    static_assert(PER <= NDG + INJ, "one stored strip per threadgroup");
    threadgroup T xs[H];
    threadgroup float npart[8];
    float v[PER];
    T n_mine = T(0.0f);
    const size_t base = (size_t)row * K + (size_t)s * H;
    // The norm weights do not depend on the sum of squares: load them with x.
    const device T* wp = w + (size_t)s * H;
    float wv[PER];
    for (int i = 0; i < PER; ++i) {
        const int k = t + i * 256;
        wv[i] = (k < H) ? float(wp[k]) : 0.0f;
    }
    const float e = eps;
    float ss = 0.0f;

    const device T* xp = x + base;
    for (int i = 0; i < PER; ++i) {
        const int k = t + i * 256;
        v[i] = (k < H) ? float(xp[k]) : 0.0f;
        ss += v[i] * v[i];
    }
    ss = simd_sum(ss);
    if (lane == 0) npart[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += npart[i];
    const float inv = metal::rsqrt(tot / float(H) + e);
    for (int i = 0; i < PER; ++i) {
        const int k = t + i * 256;
        if (k < H) {
            const T y = T(v[i] * inv * (1.0f + wv[i]));
            xs[k] = y;
            if (i == int(g)) n_mine = y;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool down_tg = g < NDG;
    const int ks = int(s);
    device float* pp = parts + ((size_t)row * KS + ks) * PR;
    if (down_tg) {
        constexpr int PF = hc_pack_factor<BITS_D>();
        constexpr int BP = hc_bytes_per_pack<BITS_D>();
        constexpr int ROW_BYTES = K * BP / PF;
        constexpr int PPT = 2;
        constexpr int VPT = PF * PPT;
        constexpr int BLOCK = VPT * 32;
        constexpr int SCALE_STEP = GS_D / VPT;
        const int out_row = int(g) * ROWS_TG + int(sg) * RPS;
        const device uint8_t* wq = (const device uint8_t*)down_w
            + out_row * ROW_BYTES + ks * (SLICE * BP / PF) + int(lane) * PPT * BP;
        const device T* sp = down_s + out_row * GROUPS + ks * (SLICE / GS_D)
            + int(lane) / SCALE_STEP;
        const device T* bp = down_b + out_row * GROUPS + ks * (SLICE / GS_D)
            + int(lane) / SCALE_STEP;
        const threadgroup T* xp = xs + int(lane) * VPT;
        float result[RPS] = {0.0f};
        float xv[VPT];
        constexpr int TAIL = SLICE % BLOCK;
        for (int k = 0; k < SLICE - TAIL; k += BLOCK) {
            float sum = hc_load_vector_tg<T, VPT, BITS_D>(xp, xv);
            for (int r = 0; r < RPS; ++r) {
                result[r] += hc_qdot<VPT, BITS_D>(
                    wq + r * ROW_BYTES, xv,
                    float(sp[r * GROUPS]), float(bp[r * GROUPS]), sum);
            }
            wq += BLOCK * BP / PF;
            sp += BLOCK / GS_D;
            bp += BLOCK / GS_D;
            xp += BLOCK;
        }
        // Load only lanes inside the tail; all lanes must join simd_sum.
        if (TAIL > 0 && int(lane) * VPT < TAIL) {
            float sum = hc_load_vector_tg<T, VPT, BITS_D>(xp, xv);
            for (int r = 0; r < RPS; ++r) {
                result[r] += hc_qdot<VPT, BITS_D>(
                    wq + r * ROW_BYTES, xv,
                    float(sp[r * GROUPS]), float(bp[r * GROUPS]), sum);
            }
        }
        for (int r = 0; r < RPS; ++r) {
            float v = simd_sum(result[r]);
            if (lane == 0) pp[out_row + r] = v;
        }
    } else if (INJ != 0 && int(sg) < HC) {
        constexpr int PF = hc_pack_factor<BITS_I>();
        constexpr int BP = hc_bytes_per_pack<BITS_I>();
        constexpr int ROW_BYTES = K * BP / PF;
        constexpr int VPT = PF;
        constexpr int BLOCK = VPT * 32;
        constexpr int SCALE_STEP = GS_I / VPT;
        const int r = int(sg);
        const device uint8_t* wq = (const device uint8_t*)inject_w
            + r * ROW_BYTES + ks * (SLICE * BP / PF) + int(lane) * BP;
        const device T* sp = inject_s + r * GROUPS_I + ks * (SLICE / GS_I)
            + int(lane) / SCALE_STEP;
        const device T* bp = inject_b + r * GROUPS_I + ks * (SLICE / GS_I)
            + int(lane) / SCALE_STEP;
        const threadgroup T* xp = xs + int(lane) * VPT;
        float result = 0.0f;
        float xv[VPT];
        constexpr int TAIL = SLICE % BLOCK;
        for (int k = 0; k < SLICE - TAIL; k += BLOCK) {
            float sum = hc_load_vector_tg<T, VPT, BITS_I>(xp, xv);
            result += hc_qdot<VPT, BITS_I>(wq, xv, float(sp[0]), float(bp[0]), sum);
            wq += BLOCK * BP / PF;
            sp += BLOCK / GS_I;
            bp += BLOCK / GS_I;
            xp += BLOCK;
        }
        if (TAIL > 0 && int(lane) * VPT < TAIL) {
            float sum = hc_load_vector_tg<T, VPT, BITS_I>(xp, xv);
            result += hc_qdot<VPT, BITS_I>(wq, xv, float(sp[0]), float(bp[0]), sum);
        }
        float v = simd_sum(result);
        if (lane == 0) pp[R + r] = v;
    }
    if (int(g) < PER && int(t) + int(g) * 256 < H) {
        const size_t at = base + int(t) + int(g) * 256;
        xn[at] = n_mine;
    }
)msl";
inline const string up_mix=R"msl(
    constexpr int PF = hc_pack_factor<BITS_U>();
    constexpr int BP = hc_bytes_per_pack<BITS_U>();
    constexpr int ROW_BYTES = R * BP / PF;
    constexpr int GROUPS_R = R / GS_U;
    constexpr int CH = 2 * PF;
    constexpr int NC = R / CH;
    static_assert(HC == 4 && NO % 32 == 0 && TGS >= R && TGS % NC == 0,
                  "up tiles: four streams, whole simdgroups, whole chunk rows");
)msl"+string(rattle::hc_mix);

}

namespace native {
struct MixLayout {
    size_t down_rows,down_groups,down_threads,up_rows,up_groups,up_threads;
};
inline constexpr MixLayout mix_layout(unsigned rows,unsigned inject){
    auto mix_schedule=[](unsigned width,unsigned groups,unsigned threads,
                         unsigned outputs,unsigned up_groups,unsigned up_threads){
        return MixLayout{width,groups,threads,outputs,up_groups,up_threads};
    };
#include "rattle/mix_layout.inc"
}

inline string mix_down(const string& name,size_t rows){
    return "kernel void "+name+R"msl((device const half* x,device const half* w,
                       device const uint* down_w,device const half* down_s,device const half* down_b,
                       device half* xn,device float* parts,
#if INJ
                       device const uint* inject_w,device const half* inject_s,device const half* inject_b,
#endif
                       uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
                       uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
                       uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
                       uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]){
    constexpr int RPS=)msl"+to_string(rows)+R"msl(;
    constexpr float eps=1e-6f;
#if !INJ
    const device uint* inject_w=down_w;
    const device half* inject_s=down_s;
    const device half* inject_b=down_b;
#endif
)msl"+hc::norm_down+R"msl(
}
)msl";
}

inline constexpr auto mix_window=mix_layout(2,0);
inline const string mix_source="#include <metal_stdlib>\n"+hc::projection_math+
    "constant constexpr int NO="+to_string(mix_window.up_rows)+",TGS="+to_string(mix_window.up_threads)+";\n"+R"msl(
using T=half;
constant constexpr int K=8192,H=2048,R=256,HC=4;
constant constexpr int GS_D=64,GS_I=64,GS_U=64;
)msl"+mix_down("hc_down_single",mix_layout(1,0).down_rows)+mix_down("hc_down",mix_window.down_rows)+R"msl(
kernel void hc_up(device const half* xn,device const float* parts,
                     device const uint* up_w,device const half* up_s,device const half* up_b,
                     device half* mixed,
#if INJ
                     device half* inj,
#endif
                     uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
                     uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]){
#if !INJ
    device half* inj=mixed;
#endif
)msl"+hc::up_mix+R"msl(
}
)msl";
inline string mix_program(int down,int up,int inject){
    return "#define BITS_D "+to_string(down)+"\n#define BITS_U "+to_string(up)+
        "\n#define BITS_I "+to_string(inject?inject:down)+"\n#define INJ "+to_string(int(inject!=0))+"\n"+mix_source;
}

inline pair<A,A> mix_layer(const Weights& w,const string& prefix,const A& h,bool inject=true){
    auto d=prefix+"input_mix_weight_down",u=prefix+"input_mix_weight_up",b=prefix+"block_inject_weight";
    int n=h.shape(0);
    int db=w.formats.at(d).second,ub=w.formats.at(u).second,ib=inject?w.formats.at(b).second:0;
    static thread_local map<array<int,3>,array<shared_ptr<Plan>,4>> layouts;
    auto& plans=layouts[{db,ub,ib}];
    if(!plans[0]){
        Library lib(mix_program(db,ub,ib));
        auto single=lib.pipeline("hc_down_single"),down=lib.pipeline("hc_down"),up=lib.pipeline("hc_up");
        for(size_t rows=1;rows<=4;rows++){
            auto layout=mix_layout(rows,inject);
            vector<Binding> first{in(0),in(1),in(2),in(3),in(4),tmp(0),tmp(1)};
            vector<Binding> second{tmp(0),tmp(1),in(5),in(6),in(7),out(0)};
            if(inject){
                first.insert(first.end(),{in(8),in(9),in(10)});
                second.push_back(out(1));
            }
            plans[rows-1]=make_shared<Plan>(vector<Dispatch>{
                {rows==1?single:down,{1,layout.down_groups,rows},{layout.down_threads,1,1},std::move(first)},
                {up,{1,layout.up_groups,rows},{layout.up_threads,1,1},std::move(second)}
            },initializer_list<size_t>{rows*8192*2,rows*4*260*4});
        }
    }
    vector<A> inputs{h,w.at(prefix+"hc_norm.weight")};
    auto append=[&](const string& key){
        for(auto suffix:{".weight",".scales",".biases"}) inputs.push_back(w.at(key+suffix));
    };
    append(d);
    append(u);
    auto& plan=plans.at(n-1);
    if(!inject) return {A({n,2048},gbr::float16,plan,inputs),halfval(0)};
    append(b);
    auto result=A::make_arrays({{n,2048},{n,4,1}},{gbr::float16,gbr::float16},plan,inputs);
    return {result[0],result[1]};
}
}
