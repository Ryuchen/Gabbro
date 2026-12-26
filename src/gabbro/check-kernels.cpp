#include "decode.h"
#include "host.h"
#include <random>
#include <malloc/malloc.h>
#include <CommonCrypto/CommonDigest.h>

static int fingerprint(const char* model){
    studio_host();
    Weights w(model);
    auto digest=[](const string& label,const A& value){
        auto x=gbr::contiguous(value);
        gbr::eval(x);
        unsigned char hash[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256(x.data<unsigned char>(),x.nbytes(),hash);
        printf("%s ",label.c_str());
        for(auto byte:hash) printf("%02x",byte);
        puts("");
    };
    {
        Session s(w);
        s.prompt_length=128;
        for(int n:{128,1,1,1,2,2,3,3,4,4}){
            vector<int> ids(n);
            iota(ids.begin(),ids.end(),1000+s.offset);
            s.position.emplace(s.offset);
            s.verifying=n>1 && s.offset>0;
            auto input=native::token_streams(w,A(ids.begin(),{n},gbr::int32));
            for(int i=0;i<40;i++){
                auto prefix=w.root+"layers."+to_string(i)+".";
                auto& cache=s.layers[i];
                bool linear=i%4!=3;
                if(i==1){
                    auto emb=s.prepare_ple(w.read_rows(ids,s.prev,s.older));
                    input=s.ple(prefix+"ple.",input,emb);
                    digest("PLE "+to_string(s.offset),input);
                    digest("PLE window "+to_string(s.offset),s.ple_state.value());
                }
                auto label="layer "+to_string(i)+" at "+to_string(s.offset);
                auto hidden=s.layer(prefix,i,input);
                digest(label,hidden);
                if(n==s.prompt_length){
                    Cache isolated;
                    vector<A> checkpoints;
                    auto [x,scale]=s.mix(prefix+"attn_hyper_connection.",input);
                    digest(label+" HC",x);
                    auto branch=linear?s.recurrent(prefix+"linear_attn.",x,isolated,checkpoints):
                        s.attend_range(prefix+"self_attn.",x,isolated,0);
                    digest(label+" branch",branch);
                    auto residual=Session::write(input,branch,scale);
                    digest(label+" residual",residual);
                    auto [in,gate]=s.mix(prefix+"mlp_hyper_connection.",residual);
                    auto experts=s.moe(prefix+"mlp.",in);
                    digest(label+" experts",experts);
                    auto expected=Session::write(residual,experts,gate);
                    gbr::eval(expected);
                    if(hidden.shape()!=expected.shape() || hidden.dtype()!=expected.dtype() ||
                       memcmp(hidden.data<uint16_t>(),expected.data<uint16_t>(),expected.nbytes()))
                        throw runtime_error("Layer output differs from its individual operators");
                }
                if(linear){
                    digest(label+" convolution",cache.conv.value());
                    digest(label+" state",cache.state.value());
                }else{
                    auto end=cache.keys.value().shape();
                    end[2]=s.offset+n;
                    digest(label+" keys",gbr::slice(cache.keys.value(),{0,0,0,0},end));
                    digest(label+" values",gbr::slice(cache.values.value(),{0,0,0,0},end));
                    digest(label+" index",rows(cache.index.value(),0,16+(s.offset+n)/4));
                }
                input=hidden;
            }
            if(s.verifying){
                if(s.windows.size()!=61 || s.history.size()!=30)
                    throw runtime_error("Incomplete verification window");
                for(const auto& states:s.history)
                    if(states.size()!=size_t(n-1)) throw runtime_error("Missing GDN checkpoints");
                s.windows.clear();
                s.history.clear();
            }
            s.offset+=n;
        }
        if(s.captures!=160 || s.replays!=200) throw runtime_error("Missing layer graph replay");
    }
    vector<int> prompt(256);
    iota(prompt.begin(),prompt.end(),1000);
    {
        Session s(w);
        s.prompt_length=prompt.size();
        digest("prefill",s.forward(prompt));
        auto hidden=s.forward({310});
        digest("decode",hidden);
        Session draft(w);
        Cache speculative,confirmed;
        for(auto cache:{&speculative,&confirmed}){
            gbr::eval(draft.draft({311},hidden,*cache,0));
            gbr::eval(draft.draft({312},hidden,*cache,1));
        }
        gbr::eval(draft.draft({313},hidden,speculative,2));
        gbr::eval(draft.draft({314},hidden,speculative,3));
        for(int pos:{2,3}){
            auto a=draft.draft({400+pos},hidden,speculative,pos);
            auto b=draft.draft({400+pos},hidden,confirmed,pos);
            gbr::eval(vector<A>{a,b});
            if(memcmp(a.data<uint16_t>(),b.data<uint16_t>(),a.nbytes()))
                throw runtime_error("Rejected draft changed the confirmed prefix");
            digest("draft "+to_string(pos),a);
        }
        digest("logits",s.predict(s.forward({311}),w.root));
        for(size_t i=0;i<std::size(s.layers);i++)
            if(s.layers[i].state) digest("state "+to_string(i),*s.layers[i].state);
    }
    for(int depth:{0,3}){
        Sampling options;
        options.depth=depth;
        options.limit=32;
        options.adaptive=false;
        Prefix prefix;
        vector<int> expected;
        auto cold=generate(w,prompt,options,[&](int token){
            expected.push_back(token);
            printf("%d ",token);
            return true;
        },nullptr,depth?&prefix:nullptr);
        puts("");
        if(!depth){
            options.chunk=64;
            options.limit=1;
            vector<int> first;
            auto split=generate(w,prompt,options,[&](int token){first.push_back(token);return true;});
            Session serial(w);
            serial.prompt_length=prompt.size();
            for(int end:{64,128,192,255})
                gbr::eval(serial.forward({prompt.begin()+serial.offset,prompt.begin()+end}));
            auto logits=serial.predict(serial.forward({prompt.back()}),w.root);
            if(first!=vector<int>{options.sample(logits)} || split.overlaps!=4)
                throw runtime_error("Chunked PLE changed the first token or missed a prefetch");
            continue;
        }
        if(cold.drafted==0 || prefix.probe(prompt,true)!=prompt.size() || prefix.probe(prompt,false))
            throw runtime_error("Missing or misplaced speculative checkpoint");
        vector<int> interrupted;
        try{
            generate(w,prompt,options,[&](int token){
                interrupted.push_back(token);
                if(interrupted.size()==2) throw Cancelled{};
                return true;
            },nullptr,&prefix);
            throw runtime_error("Speculative generation did not cancel");
        }catch(const Cancelled&){
            if(interrupted.size()!=2 || expected.size()<2 || !equal(interrupted.begin(),interrupted.end(),expected.begin()))
                throw runtime_error("Wrong speculative output before cancellation");
        }
        interrupted.clear();
        auto stopped=generate(w,prompt,options,[&](int token){
            interrupted.push_back(token);
            return interrupted.size()<2;
        },nullptr,&prefix);
        if(!stopped.stopped || stopped.generated!=2 || interrupted!=vector<int>(expected.begin(),expected.begin()+2))
            throw runtime_error("Wrong speculative output after stream closed");
        vector<int> actual;
        auto resumed=generate(w,prompt,options,[&](int token){
            actual.push_back(token);
            return true;
        },nullptr,&prefix);
        if(resumed.cached!=int(prompt.size()) || actual!=expected ||
           resumed.drafted!=cold.drafted || resumed.accepted!=cold.accepted)
            throw runtime_error("Cancellation changed speculative checkpoint replay");
    }
    Vision vision(w);
    for(auto [h,b]:vector<pair<int,int>>{{32,32},{64,96},{128,128},{224,256},{256,256},{320,480},{512,512},{1024,1024}}){
        vector<uint8_t> v(h*b*4),u(v.size());
        for(size_t i=0;i<v.size();i++){v[i]=(i*71+i/443)%256;u[i]=(i*23+i/7)%256;}
        digest("vision "+to_string(h),vision.encode(v,h,b,h==b?v:u));
    }
    if(ane::ane_fw_events_available()){
        DraftProjection projection(w,AneMode::on);
        vector<float> data(2050*2048);
        for(size_t i=0;i<data.size();i++) data[i]=sin(i*0.017)+cos(i*0.11);
        auto x=rows(A(data.begin(),{2050,2048},gbr::float16),1,2050);
        digest("ane",projection.project_shared(w,x,x));
    }
    return 0;
}

#ifdef GABBRO_NATIVE_CHECK
static void check_activation_views(){
    auto shape=gbr::Shape{1,512};
    auto allocate=[&]{
        A value(shape,gbr::float16,nullptr,vector<A>{});
        native::Workspace::activation(gbr::default_stream(gbr::Device::gpu),value);
        return value;
    };
    auto saved=[&]{
        auto value=allocate();
        value.data<_Float16>()[17]=7;
        auto view=gbr::slice(value,{0,17},{1,18});
        gbr::eval(view);
        return view;
    }();
    auto second=allocate(),third=allocate();
    second.data<_Float16>()[17]=8;
    third.data<_Float16>()[17]=9;
    if(saved.item<_Float16>()!=7 || second.data<_Float16>()[17]!=8)
        throw runtime_error("Reused a live activation or slice");
    int values[]={1,2,3,4,5,6,7,8,9};
    A matrix(values,{3,3},gbr::int32);
    auto retained=rows(gbr::concatenate({matrix,rows(matrix,0,1)},0),1,2);
    gbr::async_eval({retained});
    auto columns=gbr::transpose(matrix,{1,0});
    auto packed=gbr::concatenate({rows(columns,0,2),rows(matrix,1,2),rows(columns,2,3)},0);
    gbr::eval(packed);
    int expected[]={1,4,7,2,5,8,4,5,6,3,6,9};
    if(packed.shape()!=gbr::Shape{4,3} || memcmp(packed.data<int>(),expected,sizeof expected))
        throw runtime_error("Incorrect packed activation rows");
    if(memcmp(retained.data<int>(),values+3,3*sizeof(int)))
        throw runtime_error("Overwrote an asynchronous view of packed rows");
}

static void check_graph_lifetimes(){
    using namespace native;
    array<_Float16,rattle::model::experts> zeros{};
    A logits(zeros.begin(),{1,rattle::model::experts},gbr::float16);
    auto active=gbr::get_active_memory();
    auto scores=verify::route(logits).second;
    gbr::eval(scores);
    if(scores.data<_Float16>()[0]!=0.125f || gbr::get_active_memory()!=active+scores.buffer().metal()->length())
        throw runtime_error("Keeping route scores retained the unused expert IDs or changed their weights");
    auto pipe=Library(R"msl(
        #include <metal_stdlib>
        using namespace metal;
        kernel void plus_one_pair(device const float* a,device const float* b,device float* result){
            result[0]=a[0]+b[0];
        }
    )msl").pipeline("plus_one_pair");
    auto step=make_shared<Plan>(vector<Dispatch>{{pipe,{1,1,1},{1,1,1},{in(0),in(1),out(0)}}},
                                initializer_list<size_t>{});
    auto add=[&](const A& a,const A& b){return A({1},gbr::float32,step,{a,b});};
    A x({2.f});
    auto a=add(x,x),b=add(a,x),c=add(b,x),d=add(a,c);
    replay::Graph graph({x},{add(d,x)});
    auto& plan=dynamic_cast<const Plan&>(*graph.ops.at(0).primitive);
    if(plan.workspace->length()>Workspace::capacity+512+sizeof(float))
        throw runtime_error("Graph retained a fourth temporary after its last read");
    auto view=gbr::reshape(a,{1,1});
    replay::Graph mixed({x},{a,add(view,view)});
    auto replayed=mixed.run({A({4.f})});
    if(replayed[0].item<float>()!=8 || replayed[1].item<float>()!=16)
        throw runtime_error("Graph consumed a repeated view or exported tensor");
    A constant({5.f});
    replay::Graph shared({x},{add(a,constant),add(constant,a)});
    auto sums=shared.run({A({3.f})});
    if(sums[0].item<float>()!=11 || sums[1].item<float>()!=11 || shared.constants.size()!=1)
        throw runtime_error("Graph lost a shared constant or an output");
    replay::Graph aliases({x},{constant,a,x,a,add(a,constant)});
    auto exported=aliases.run({A({4.f})});
    if(exported.size()!=5 || exported[0].item<float>()!=5 || exported[1].item<float>()!=8 ||
       exported[2].item<float>()!=4 || exported[3].id()!=exported[1].id() || exported[4].item<float>()!=13)
        throw runtime_error("Replay changed a constant, direct input or repeated export");
    replay::Graph identity({x},{x,constant});
    auto direct=identity.run({A({7.f})});
    if(direct[0].item<float>()!=7 || direct[1].item<float>()!=5)
        throw runtime_error("Empty graph lost an input or constant");
    replay::Graph branch({x},{a,add(b,b)});
    auto outputs=branch.run({A({3.f})});
    if(outputs[0].item<float>()!=6 || outputs[1].item<float>()!=18)
        throw runtime_error("Replay lost a branch or repeated input");
    try{
        branch.run({A({2.f,4.f})});
        throw runtime_error("Replay accepted a different input shape");
    }catch(const invalid_argument&){}
    auto first=graph.run({x}).front();
    auto second=graph.run({A({3.f})}).front();
    gbr::eval({first,second});
    if(first.item<float>()!=14 || second.item<float>()!=21)
        throw runtime_error("Graph reused a live branch or replay output");
}

static void check_failed_graph(){
    struct Injected {};
    struct Failure final:gbr::Primitive {
        const char* name()const override{return "Failure";}
        void eval_gpu(const vector<A>&,vector<A>&)override{throw Injected{};}
    };
    auto start=gbr::get_active_memory();
    try{
        A x({1.f,2.f});
        gbr::eval(A({2},gbr::float16,make_shared<Failure>(),{gbr::astype(x,gbr::float16)}));
        throw runtime_error("Failed graph returned normally");
    }catch(const Injected&){
        if(gbr::get_active_memory()!=start) throw runtime_error("Failed graph retained buffers");
    }
}
int main(int argc,char** argv){
    check_activation_views();
    check_graph_lifetimes();
    check_failed_graph();
    return argc==2?fingerprint(argv[1]):2;
}
#else
#include "sparse_gqa_attention.h"
inline void configure_mlx(){
    // MLX reads command buffer limits when it initializes the Metal device.
    if(setenv("MLX_MAX_OPS_PER_BUFFER","64",0) || setenv("MLX_MAX_MB_PER_BUFFER","512",0))
        throw std::runtime_error("Unable to configure MLX command buffers");
}

#include "reference/hc_projection.h"
namespace hc {
inline pair<A,A> decode(const Weights& w,const string& p,const A& h,bool inject){
    static auto down=mx::fast::metal_kernel("m1_hc_norm_down",
        {"x","w","eps","down_w","down_s","down_b","inject_w","inject_s","inject_b"},
        {"xn","parts"},reference::norm_down,reference::projection_math);
    static auto up=mx::fast::metal_kernel("m1_hc_up_mix",
        {"xn","parts","up_w","up_s","up_b"},{"mixed","inj"},rattle::msl::hc_up,reference::projection_math);
    auto d=p+"input_mix_weight_down",u=p+"input_mix_weight_up",b=inject?p+"block_inject_weight":d;
    auto [dg,db]=w.formats.at(d);
    auto [ig,ib]=w.formats.at(b);
    auto [ug,ub]=w.formats.at(u);
    auto append=[&](vector<A>& args,const string& prefix){
        for(auto suffix:{".weight",".scales",".biases"}) args.push_back(w.at(prefix+suffix));
    };
    int n=h.shape(0);
    vector<A> args={h,w.at(p+"hc_norm.weight"),A(1e-6f)};
    append(args,d);
    append(args,b);
    auto parts=down(args,{{n,8192},{n,4,260}},{mx::float16,mx::float32},
        {256,4*(32+int(inject)),n},{256,1,1},
        {{"T",mx::float16},{"BITS_D",db},{"BITS_I",ib},{"GS_D",dg},{"GS_I",ig},
         {"K",8192},{"H",2048},{"R",256},{"HC",4},{"INJ",int(inject)},{"RPS",1}},nullopt,false,{});
    append(parts,u);
    auto result=up(parts,{{n,2048},{n,4,1}},{mx::float16,mx::float16},{320,256,n},{320,1,1},
        {{"T",mx::float16},{"BITS_U",ub},{"GS_U",ug},{"K",8192},{"R",256},{"HC",4},
         {"H",2048},{"INJ",int(inject)},{"NO",32},{"TGS",320}},nullopt,false,{});
    return {result[0],result[1]};
}
}
// Independent MLX launches for shared and unshared expert projections.
namespace verify {
// Adapted from oMLX qwen35_moe_routed_decode and the local D30 vec/prevec kernels.
inline string code(string src,int bits){
    for(auto name:{"rt","rd","st","sd","gt"}){
        string key=string(name)+"::qmv_rows<";
        string variant=name[0]=='r'?to_string(bits)+",64,":name[0]=='s'?"8,128,":"8,64,";
        for(auto pos=src.find(key);pos!=string::npos;pos=src.find(key))
            src.replace(pos,key.size(),"project<"+variant);
    }
    return src;
}
inline const string up_body=R"msl(
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int ROWS = NSG * RPS;
    // Each SIMD group projects one shared expert channel across the window.
    // Reuse both weight vectors without reordering a token's FP32 reduction.
    constexpr int SHARED = NS / NSG;
    const int block = int(threadgroup_position_in_grid.y);
    if constexpr (SHARE) {
      if (block >= M && block < M + SHARED) {
        const int row = (block - M) * NSG + int(simd_gid);
        float gate[M]={}, up[M]={};
        for(int start=0; start<K; start+=256){
          int col=start+int(simd_lid)*8;
          auto wg=(const device uchar*)sg_w+row*K+col;
          auto wu=(const device uchar*)su_w+row*K+col;
          int group=row*(K/128)+col/128;
          float gs=sg_s[group],gb=sg_b[group],us=su_s[group],ub=su_b[group];
          float g[8],u[8];
          for(int i=0;i<8;i++){g[i]=wg[i];u[i]=wu[i];}
          for(int t=0;t<M;t++){
            float sum=0,dg=0,du=0;
            for(int i=0;i<8;i++){
              float a=x[t*K+col+i];
              sum+=a;
              dg+=a*g[i];
              du+=a*u[i];
            }
            gate[t]+=gs*dg+sum*gb;
            up[t]+=us*du+sum*ub;
          }
        }
        for(int t=0;t<M;t++){
          float pair[2]={simd_sum(gate[t]),simd_sum(up[t])};
          swiglu_store<T,1>(pair,y+t*(TOPK*NI+NS+1)+TOPK*NI+row,simd_lid);
        }
        return;
      }
    }
    const int routed = SHARE && block>=M ? block-SHARED : block;
    const int window_row = routed % M;
    int b = routed / M;
    if constexpr (SHARE) {if (b) b+=NS/ROWS;}
    float result[2 * RPS];
    const auto routes=rhs; const auto inputs=x; const auto outputs=y;
    const auto x_row = x + window_row * K;
    const auto rhs_row = rhs + window_row * TOPK;
    const auto y_row = y + window_row * (TOPK * NI + NS + 1);
    {
    const auto x = x_row;
    const auto rhs = rhs_row;
    const auto y = y_row;

    if (b == 0) {
      // shared_expert_gate: MLX's qmv for its one output row. First in the
      // grid, so its serial K walk overlaps the expert blocks.
      if (simd_gid == 0) {
        gt::qmv_rows<T, K, 1, 0>(
            (const device uint8_t*)g_w, g_s, g_b, 0,
            (const device uint8_t*)g_w, g_s, g_b, 0,
            x, simd_lid, result);
        if (simd_lid == 0) {
          y[TOPK * NI + NS] = static_cast<T>(result[0]);
        }
      }
      return;
    }
    if (b <= NS / ROWS) {
      const int out_row = (b - 1) * ROWS + int(simd_gid) * RPS;
      st::qmv_rows<T, K, RPS, RPS>(
          (const device uint8_t*)sg_w, sg_s, sg_b, out_row,
          (const device uint8_t*)su_w, su_s, su_b, out_row,
          x, simd_lid, result);
      swiglu_store<T, RPS>(result, y + TOPK * NI + out_row, simd_lid);
      return;
    }
    b -= 1 + NS / ROWS;

    const int slot = b / (NI / ROWS);
    const int out_row = (b % (NI / ROWS)) * ROWS + int(simd_gid) * RPS;
    const size_t expert = size_t(rhs[slot]);
    if constexpr (SHARE) {
      // Pair consecutive occurrences of each expert. The two original
      // slots own disjoint channels and each writes both token rows.
      uint pos=window_row*TOPK+slot;
      uint matches=simd_sum((simd_lid<M*TOPK && routes[min(simd_lid,uint(M*TOPK-1))]==expert)
                             ? 1u<<simd_lid : 0u);
      uint lower=matches & ((1u<<pos)-1);
      bool second=popcount(lower)&1;
      uint rest=matches & ~lower & ~(1u<<pos);
      if(second || rest){
        uint peer=second?31-clz(lower):ctz(rest);
        int row=out_row+int(second);
        float2 pair[2];
        rt::qmv_rows<T,K,1,1>(
          (const device uint8_t*)w,scales,biases,expert*(2*NI)+row,
          (const device uint8_t*)w,scales,biases,expert*(2*NI)+NI+row,
          x,simd_lid,pair,inputs+(peer/TOPK)*K);
        float a[2]={pair[0].x,pair[1].x},b[2]={pair[0].y,pair[1].y};
        swiglu_store<T,1>(a,y+slot*NI+row,simd_lid);
        swiglu_store<T,1>(b,outputs+(peer/TOPK)*(TOPK*NI+NS+1)+(peer%TOPK)*NI+row,simd_lid);
        return;
      }
    }
    rt::qmv_rows<T, K, RPS, RPS>(
        (const device uint8_t*)w, scales, biases, expert * (2 * NI) + out_row,
        (const device uint8_t*)w, scales, biases, expert * (2 * NI) + NI + out_row,
        x, simd_lid, result);
    swiglu_store<T, RPS>(result, y + size_t(slot) * NI + out_row, simd_lid);
    }
)msl";
inline const string down_body=R"msl(
    const uint3 tid = threadgroup_position_in_grid;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int window_row = int(tid.y) % M;
    const int out_row = int(tid.y) / M * RPS;
    const int slot = int(simd_gid);
    threadgroup T part[NPART * RPS];
    float result[RPS];
    const auto x_row = x + window_row * (TOPK * K + KS + 1);
    const auto rhs_row = rhs + window_row * TOPK;
    const auto scores_row = scores + window_row * TOPK;
    const auto y_row = y + window_row * N;
    {
    const auto x = x_row;
    const auto rhs = rhs_row;
    const auto scores = scores_row;
    const auto y = y_row;

    if (slot == TOPK) {
      sd::qmv_rows<T, KS, RPS, 0>(
          (const device uint8_t*)sd_w, sd_s, sd_b, out_row,
          (const device uint8_t*)sd_w, sd_s, sd_b, out_row,
          x + TOPK * K, simd_lid, result);
    } else

    {
      const size_t expert = size_t(rhs[slot]);
      rd::qmv_rows<T, K, RPS, 0>(
          (const device uint8_t*)w, scales, biases, expert * N + out_row,
          (const device uint8_t*)w, scales, biases, expert * N + out_row,
          x + slot * K, simd_lid, result);
    }
    if (simd_lid == 0) {
      for (int row = 0; row < RPS; row++) {
        part[slot * RPS + row] = static_cast<T>(result[row]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0 && int(simd_lid) < RPS) {
      // fused_moe_combine's arithmetic: each product and each add rounds to
      // T; the k-sum is MLX's one-row col_reduce_small (lane j % 8 folds
      // rows j, j + 8 onto +0, then lanes 1..7 add onto lane 0 in order).
      const int h = out_row + int(simd_lid);
      T lane[8];
      for (int l = 0; l < 8; ++l) {
        lane[l] = T(0.0f);
      }
      for (int j = 0; j < TOPK; ++j) {
        const T p = T(float(part[j * RPS + int(simd_lid)]) * float(scores[j]));
        lane[j % 8] = T(float(p) + float(lane[j % 8]));
      }
      T acc = lane[0];
      for (int l = 1; l < 8; ++l) {
        acc = T(float(lane[l]) + float(acc));
      }
      T sg;
      if constexpr (metal::is_same<T, half>::value) {
        sg = gabbro_mlx_sigmoid<T>(x[TOPK * K + KS]);
      } else {
        const float g = float(x[TOPK * K + KS]);
        const T e = T(1.0f + float(T(metal::precise::exp(metal::abs(g)))));
        const T sy = T(metal::precise::divide(1.0f, float(e)));
        sg = g < 0.0f ? sy : T(1.0f - float(sy));
      }
      const T sh = T(float(sg) * float(part[TOPK * RPS + int(simd_lid)]));
      y[h] = T(float(acc) + float(sh));
    }
    }
)msl";
struct Kernels {
    mx::fast::CustomKernelFunction up,down;
    Kernels(bool pre,int bits){
        string suffix=(pre?"prevec":"vec")+to_string(bits);
        up=mx::fast::metal_kernel("m1_gate_"+suffix,
            {"x","w","scales","biases","rhs","sg_w","sg_s","sg_b","su_w","su_s","su_b",
             "g_w","g_s","g_b"},{"y"},code(up_body,bits),header);
        down=mx::fast::metal_kernel("m1_down_"+suffix,
            {"x","w","scales","biases","sd_w","sd_s","sd_b","rhs","scores"},
            {"y"},code(down_body,bits),header);
    }
};
inline A window(const Weights& weights,const string& p,const A& x,const A& idx,const A& scores,bool share){
    static map<pair<int,bool>,Kernels> kernels;
    int m=x.shape(0);
    int bits=weights.formats.at(p+"switch_mlp.gate_up").second;
    auto& k=kernels.try_emplace(pair{bits,m==4},m==4,bits).first->second;
    auto inputs=expert_inputs(weights,p,x);
    vector<A> args(inputs.begin(),inputs.begin()+13);
    args.insert(args.begin()+4,idx);
    // M gate blocks, shared channels, then 8 routed experts per token.
    int blocks=rattle::rattle_gate_blocks(m,share);
    auto h=k.up(args,{{m,4609}},{mx::float16},{32,2*blocks,1},{32,2,1},
        {{"T",mx::float16},{"K",2048},{"NI",512},{"NS",512},{"RPS",2},{"NSG",2},{"SHARE",int(share)},{"TOPK",8},{"M",m}},
        nullopt,false,{}).at(0);
    args={h};
    args.insert(args.end(),inputs.begin()+13,inputs.end());
    args.insert(args.end(),{idx,scores});
    int rps=m==1?2:4;
    return k.down(args,{{m,2048}},{mx::float16},{32,9*2048/rps*m,1},{32,9,1},
        {{"T",mx::float16},{"K",512},{"KS",512},{"N",2048},{"TOPK",8},{"NPART",9},{"RPS",rps},{"M",m}},
        nullopt,false,{}).at(0);
}
}
static int errors=0;
A rnd(mx::Shape shape,float scale=1.f){
    static mt19937 gen(49);
    uniform_real_distribution<float> d(-scale,scale);
    int size=1;
    for(int dim:shape) size*=dim;
    vector<float> data(size);
    for(auto& val:data) val=d(gen);
    return fp16(A(data.begin(),shape,mx::float32));
}
void check(string name,A a,A b){
    auto diff=mx::abs(fp32(a)-fp32(b));
    auto mismatch=mx::sum(mx::not_equal(a,b)).item<uint32_t>();
    cout<<name<<" "<<mismatch<<"/"<<a.size()<<" max="<<mx::max(diff).item<float>()<<endl;
    if(mismatch) errors++;
}
inline A silu(const A& x) { return mx::sigmoid(x)*x; }

static A reference_embedding(const Weights& w,const A& idx){
    auto p=w.root+"embed_tokens";
    auto take=[&](string k){return mx::take(w.at(p+k),idx,0);};
    if(!w.formats.contains(p)) return take(".weight");
    auto [gs,bits]=w.formats.at(p);
    return mx::dequantize(take(".weight"),take(".scales"),take(".biases"),gs,bits);
}

static A reference_projection(const Weights& w,const string& name,const A& x,bool verify=false){
    auto [group,bits]=w.formats.at(name);
    auto project=[&](const A& input){
        return mx::quantized_matmul(input,w.at(name+".weight"),w.at(name+".scales"),
                                    w.at(name+".biases"),true,group,bits);
    };
    if(!verify) return project(x);
    vector<A> out;
    for(int i=0;i<x.shape(0);i++) out.push_back(project(rows(x,i,i+1)));
    return mx::concatenate(out,0);
}
static vector<A> grouped_blocks(const A& ids){
    auto layout=route_permutation<true>(ids);
    return {layout[2],layout[3]};
}

static void check_expert_projections(const Weights& w){
    for(auto prefix:{w.root+"layers.0.",string("mtp.layers.0.")}){
        for(int n:{1,5,15,16,127,128,129,513,1024}){
            vector<uint32_t> routes(n*8);
            for(int i=0;i<n*8;i++) routes[i]=i%3?uint32_t(i*37%256):255;
            bool sorted=n>=16;
            if(sorted) sort(routes.begin(),routes.end());
            auto ids=A(routes.begin(),sorted?mx::Shape{n*8}:mx::Shape{n,8},mx::uint32);
            for(int k:{2048,512}){
                string name=prefix+"mlp.switch_mlp."+(k==2048?"gate_up":"down_proj");
                auto& packed=w.at(name+".weight");
                auto& scale=w.at(name+".scales");
                auto& bias=w.at(name+".biases");
                int bits=w.formats.at(name).second;
                auto tokens=mx::arange(n*8,mx::uint32);
                if(sorted) tokens=mx::remainder(tokens,A(uint32_t(n)));
                else tokens=ids;
                auto input=rnd({k==2048?n:n*8,k});
                auto x=sorted?mx::expand_dims(k==2048?mx::take(input,tokens,0):input,1):
                    mx::reshape(input,{n,k==2048?1:8,1,k});
                auto expected=mx::gather_qmm(x,packed,scale,bias,nullopt,ids,true,64,bits,"affine",nullopt,sorted);
                auto actual=n<128?native::expert_rows(input,ids,tokens,packed,scale,bias,bits):
                    native::expert_matrix(input,tokens,grouped_blocks(ids),packed,scale,bias,bits);
                if(k==2048 && n>=128){
                    auto gated=native::expert_matrix<true>(input,tokens,grouped_blocks(ids),packed,scale,bias,bits);
                    check("grouped SwiGLU "+name+" n="+to_string(n),gated,native::expert_swiglu(expected));
                }
                if(actual.shape()!=expected.shape()) throw runtime_error("Expert projection layout mismatch");
                check(name+" n="+to_string(n),actual,expected);
            }
        }
    }
}

static void check_prompt_gemm(){
    mt19937 gen(731);
    for(auto [bits,group,k,n]:vector<array<int,4>>{
            {4,64,2048,2048},{5,64,2048,2048},{6,64,4096,2048},{8,64,2048,4096},
            {4,64,2048,640},{4,64,256,8192},{5,64,256,8192},{6,64,256,8192},{6,64,8192,4},{8,128,512,2048},{8,64,2048,1},{8,64,256,33},
            {8,64,256,8},{8,64,256,9},{8,64,256,32},
            {2,32,2048,1024},{3,64,2048,1024},{3,128,512,256},{5,32,4096,512},{5,32,256,33}}){
        vector<uint32_t> codes(n*k*bits/32);
        for(auto& code:codes) code=gen();
        A packed(codes.begin(),{n,k*bits/32},mx::uint32);
        auto scale=rnd({n,k/group},.025f),bias=rnd({n,k/group});
        for(int m:{1,3,4,6,7,13,14,16,17,32,33,129}){
            auto x=rnd({m,k});
            auto expected=mx::quantized_matmul(x,packed,scale,bias,true,group,bits);
            check("prompt GEMM "+to_string(bits)+"b m="+to_string(m),
                native::prompt_gemm(x,packed,scale,bias,group,bits),expected);
            if(bits==4 && k==2048 && n==2048){
                check("activated projection "+to_string(m),
                      native::prompt_gemm(x,packed,scale,bias,group,bits,false,true),hc::activate(expected));
                auto view=rows(mx::concatenate({-x,x},0),m,2*m);
                check("offset prompt GEMM "+to_string(m),native::prompt_gemm(view,packed,scale,bias,group,bits),expected);
            }
            if(m==3 || m==4 || (m==16 && bits==3)){
                vector<A> single;
                for(int i=0;i<m;i++) single.push_back(mx::quantized_matmul(
                    rows(x,i,i+1),packed,scale,bias,true,group,bits));
                check("verify projection "+to_string(bits)+"b m="+to_string(m),
                      native::prompt_gemm(x,packed,scale,bias,group,bits,true),mx::concatenate(single,0));
            }
        }
    }
}
static void check_ple(const Weights& w){
    vector<int> ids{248319,813,493,1527,248044,328,9};
    for(int i=0;i<512;i++) ids.push_back(i*479);
    const auto initial=ids;
    ids.insert(ids.end(),initial.begin(),initial.end());
    auto packed=w.read_rows(ids,77,31);
    if(packed.prev!=ids.back() || packed.older!=ids[ids.size()-2] || packed.hits<16*(int(initial.size())-2))
        throw runtime_error("PLE duplicate or history mismatch");
    auto cached=w.read_rows(ids,77,31);
    if(!cached.hits || packed.w!=cached.w || packed.s!=cached.s || packed.b!=cached.b)
        throw runtime_error("PLE cache changed packed rows");
    int count=int(packed.w.size()/16);
    auto scales=mx::view(A(packed.s.begin(),{count,4},mx::uint16),mx::bfloat16);
    auto biases=mx::view(A(packed.b.begin(),{count,4},mx::uint16),mx::bfloat16);
    auto rows=mx::dequantize(A(packed.w.begin(),{count,16},mx::uint32),scales,biases,32,4);
    A tokens(ids.begin(),{int(ids.size())},mx::int32);
    check("prompt draft embedding",native::token_streams<1>(w,tokens),reference_embedding(w,tokens));
    check("prompt streams",native::token_streams(w,tokens),mx::tile(reference_embedding(w,tokens),vector<int>{1,4}));
    auto expected=mx::reshape(fp16(rows)*w.at(w.ple+"ngram_embedding.weight_scale"),{-1,2048});
    check("Metal PLE rows",native::ple_rows(w,packed),expected);
    check("cached PLE BF16 rows",native::ple_rows(w,cached),expected);
    int prev=77,older=31;
    for(size_t t=0;t<ids.size();t++){
        auto row=w.read_rows({ids[t]},prev,older);
        if(memcmp(row.w.data(),packed.w.data()+256*t,1024) ||
           memcmp(row.s.data(),packed.s.data()+64*t,128) ||
           memcmp(row.b.data(),packed.b.data()+64*t,128))
            throw runtime_error("PLE row mismatch at token "+to_string(t));
        older=ids[t]==248044?248044:prev;
        prev=ids[t];
    }
}
static void check_json_lifetime(){
    // A reference count reaching zero does not prove that nested containers were freed.
    auto parse=[]{
        auto doc=own(json_tokener_parse(R"({"vocab":{"token":7},"merges":[["a","b"]]})"));
    };
    parse();
    malloc_statistics_t before{},after{};
    malloc_zone_statistics(nullptr,&before);
    for(int i=0;i<1024;++i) parse();
    malloc_zone_statistics(nullptr,&after);
    if(after.blocks_in_use>before.blocks_in_use+128)
        throw runtime_error("Nested JSON allocations retained after release. Check the linked json-c build.");
    cout<<"PASS nested JSON allocation lifetime"<<endl;
}
static void check_safetensors(){
    auto dir=(filesystem::temp_directory_path()/"gabbro-XXXXXX").string();
    if(!mkdtemp(dir.data())) throw runtime_error("Cannot create tensor fixture directory");
    auto path=dir+"/test.safetensors";
    struct Cleanup {
        string path,dir;
        ~Cleanup(){unlink(path.c_str());rmdir(dir.c_str());}
    } cleanup{path,dir};
    auto data=mx::arange(24,mx::float32);
    auto view=mx::transpose(mx::reshape(data,{4,6}));
    mx::save_safetensors(path,{{"strided",mx::contiguous(view)},{"count",A(17)}},{{"label","a:b"}});
    safetensors::Reader file(path);
    auto loaded=file.load();
    if(file.metadata.at("label")!="a:b" || loaded.at("count").item<int>()!=17 ||
       loaded.at("strided").shape()!=view.shape()) throw runtime_error("Invalid imported tensor metadata");
    check("MLX safetensors import",loaded.at("strided"),view);
    filesystem::remove(path);
    auto slice=rows(view,1,5);
    safetensors::save(path,{{"strided",slice},{"count",A(17)}},{{"label","a:b"}});
    auto [reference,metadata]=mx::load_safetensors(path);
    if(metadata.at("label")!="a:b" || reference.at("count").item<int>()!=17 ||
       reference.at("strided").shape()!=slice.shape()) throw runtime_error("Invalid exported tensor metadata");
    check("MLX safetensors export",reference.at("strided"),slice);
    auto bf16=mx::view(mx::arange(65536,mx::uint16),mx::bfloat16);
    mx::save_safetensors(path,{{"bf16",bf16}},{});
    safetensors::Reader weights(path);
    auto converted=weights.read(weights.tensors.at(0),true);
    check("BF16 storage bits",mx::view(converted,mx::uint16),mx::view(fp16(bf16),mx::uint16));
    for(string header:{
        R"({"x":{"dtype":"F16","shape":[2],"data_offsets":[0,2]}})",
        R"({"x":{"dtype":"F16","shape":[1],"data_offsets":[-1,2]}})",
        R"({"x":{"dtype":"F16","shape":[1],"data_offsets":[0,2]},"y":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}})",
        R"({"x":{"dtype":"F16","shape":[2147483647,2147483647,4],"data_offsets":[0,2]}})",
        R"({"x":null,"x":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}})"}){
        uint64_t len=header.size();
        ofstream out(path,ios::binary);
        out.write(reinterpret_cast<const char*>(&len),8).write(header.data(),len).write("ab",2);
        out.close();
        if(!out) throw runtime_error("Failed to create tensor fixture");
        try{ safetensors::Reader invalid(path); }
        catch(const runtime_error&){continue;}
        throw runtime_error("Invalid safetensors accepted");
    }
}
static void check_verification_depth(){
    for(int offset=0;offset<Weights::max_context;offset++){
        for(int depth=0;depth<=7 && offset+depth<Weights::max_context;depth++){
            int taken=native::verification_depth(offset,depth);
            auto same=[&](int row){return native::partitions(offset+1+row)==native::partitions(offset+1);};
            if(taken<0 || taken>depth || (taken<depth && same(taken+1)))
                throw runtime_error("Wrong verification depth at "+to_string(offset)+" depth "+to_string(depth));
            for(int row=1;row<=taken;row++)
                if(!same(row)) throw runtime_error("Verification crosses partition at "+to_string(offset+1+row));
        }
    }
}

static void check_prefix_tree(){
    vector<Prefix::Snapshot> entries;
    vector<vector<int>> queries{{}};
    for(size_t i=0;i<queries.size() && queries[i].size()<5;i++){
        for(int token:{0,1}){
            auto ids=queries[i];
            ids.push_back(token);
            queries.push_back(ids);
            if(ids.size()<=3) entries.emplace_back().tokens=ids;
        }
    }
    for(auto& a:entries) for(auto& b:entries) for(auto& c:entries){
        if(&a==&b || &a==&c || &b==&c) continue;
        Prefix::Node root;
        for(auto entry:{&a,&b,&c}) root.insert(*entry);
        for(auto& ids:queries){
            Prefix::Snapshot* expected=nullptr;
            for(auto entry:{&a,&b,&c}){
                auto& prefix=entry->tokens;
                if(prefix.size()<=ids.size() && equal(prefix.begin(),prefix.end(),ids.begin()) &&
                   (!expected || prefix.size()>expected->tokens.size())) expected=entry;
            }
            if(root.longest(ids)!=expected) throw runtime_error("Wrong longest prefix snapshot");
        }
    }
}

int main(int argc,char** argv){
    // Pin the MLX reference before the first short prompt selects a different recurrence.
    if(setenv("MLX_GATED_DELTA_CHUNK","16",1)) throw runtime_error("Unable to configure GDN reference");
    configure_mlx();
    if(argc==3 && string_view(argv[1])=="--fingerprint") return fingerprint(argv[2]);
    auto local=studio_host();
    check_json_lifetime();
    check_safetensors();
    check_verification_depth();
    {
        if(rattle::rattle_draft_capacity(5000000,0,16,248320,0,7)!=7 ||
           rattle::rattle_draft_capacity(5000000,128,16,248320,0,7)!=3 ||
           rattle::rattle_draft_capacity(5000000,128,16,248320,1,7)!=1 ||
           rattle::rattle_draft_context(2051,128)==rattle::rattle_draft_context(2052,128))
            throw runtime_error("Wrong draft capacity or sparse transition");
        CompletionPolicy pricing(3);
        pricing.cost[0]=.02;
        pricing.cost[1]=.03;
        pricing.cost[2]=.04;
        if(!pricing.extend(1,.9,1.9) || pricing.extend(1,.5,1.5))
            throw runtime_error("Unprofitable draft extension");
        pricing.cost[1]=.038;
        if(pricing.extend(1,.25,1.25))
            throw runtime_error("Marginal draft cost hid an unprofitable window");
        CompletionPolicy cost(3);
        if(cost.choose(2)!=1) throw runtime_error("Proposal exceeded remaining output");
        cost.record(1,0,.04);
        if(cost.choose(32)!=0) throw runtime_error("Missing serial cost sample");
        cost.record(0,0,.01);
        for(int d=1;d<=3;d++){
            if(cost.choose(32)!=d) throw runtime_error("Missing depth sample");
            cost.record(d,0,.06);
        }
        if(cost.choose(32)!=0 || !cost.pause) throw runtime_error("Chose an expensive window");
        CompletionPolicy probe(3);
        probe.off=1;
        if(probe.choose(32)!=2) throw runtime_error("Expected MTP probe");
        probe.record(2,1,.03);
        if(probe.backoff!=48 || probe.pause!=47 || probe.off || probe.hit[0]!=3*.90+1 || probe.hit[1]!=3*.90)
            throw runtime_error("Wrong conditional acceptance after failed probe");
        DepthPolicy adaptive(3);
        adaptive.cost[0]=.01;
        adaptive.record(3,0,.06);
        if(adaptive.choose()!=0) throw runtime_error("Failed to select serial generation");
    }
    {
        vector<float> logits(1032,-1000.f);
        logits[1]=logits[1024]=3.f;
        logits.back()=1000.f;
        A scores(logits.begin(),{1,1032},mx::float16);
        check("draft confidence excluding padding",native::draft_confidence(scores,1025),A({.5f}));
        check("draft confidence full shortlist",native::draft_confidence(scores,1032),A({1.f}));
        DraftHead draft({});
        draft.observe({81919},3,false);
        if(draft.requested!=81920) throw runtime_error("In-range rejection expanded draft vocabulary");
        draft.observe({81920},3,false);
        if(draft.requested!=248320) throw runtime_error("Missing target did not expand draft vocabulary");
        draft.observe({1},3,true);
        if(draft.requested!=248320) throw runtime_error("Adapted draft lost full projection");
    }
    {
        Sampling sample;
        sample.temperature=.8;
        sample.top_k=4;
        sample.min_p=.22;
        sample.top_p=.84;
        sample.rng.seed(403);
        vector<float> logits{1.2f,2.2f,1.9f,1.8f,1.1f,-3.f};
        for(int expected:{2,2,2,3,1,2,3,3,2,1,2,1,1,1})
            if(sample.sample_scores(logits)!=expected) throw runtime_error("Changed seeded sample");
        if(sample.rng()!=1594399241) throw runtime_error("Changed sampling stream");
        sample.min_p=0;
        sample.top_p=1;
        sample.temperature=1;
        vector<float> scores{0,-1,-2,-3,-4};
        auto reference=sample.rng;
        for(int k:{1,2,5}){
            sample.top_k=k;
            vector<double> masses;
            for(int i=0;i<k;i++) masses.push_back(exp(double(scores[i])));
            discrete_distribution<int> draw(masses.begin(),masses.end());
            for(int i=0;i<64;i++)
                if(sample.sample_scores(scores)!=draw(reference) || sample.rng!=reference)
                    throw runtime_error("Changed categorical draw or RNG consumption");
        }
    }
    {
        Sampling sample;
        sample.temperature=1;
        sample.rng.seed(12);
        vector<float> target{logf(4),logf(3),logf(2),0};
        Proposal q{0,{.8,.2,0,0}};
        auto reference=sample.rng;
        discrete_distribution<int> conditional{4,1,2,1};
        for(int i=0;i<256;i++){
            if(sample.sample_scores(target,nullptr,&q)!=conditional(reference))
                throw runtime_error("Rejection draw did not preserve the target residual");
        }
        target.assign(4,0);
        q={1,{.5,.25,.25,0}};
        if(sample.sample_scores(target,nullptr,&q)!=1)
            throw runtime_error("Rejected an equal-mass proposal");
        sample.top_k=1;
        target[3]=2;
        if(sample.sample_scores(target,nullptr,&q)!=3)
            throw runtime_error("Accepted a token outside target support");
        Proposal point;
        if(sample.sample_scores(target,&point)!=3 || point.mass!=vector<double>{0,0,0,1})
            throw runtime_error("Unnormalized draft distribution");
    }
    {
        Sampling sample;
        sample.presence=.5;
        sample.thinking_budget=1;
        vector<int> next,reported;
        sample.report=[&](const float*,int,int token){reported.push_back(token);};
        vector<float> logits(4*8);
        logits[5]=1;
        auto count=sample.generation_window({1,5,6,7},A(logits.begin(),{4,8},mx::float16),next);
        if(count!=2 || next!=vector<int>{5,248069} || reported!=next || sample.thinking_budget!=-1 ||
           sample.counts!=unordered_map<int,int>{{5,1},{248069,1}})
            throw runtime_error("Rejected draft altered thinking budget or penalties");
    }
    {
        Sampling sample;
        sample.presence=.5;
        sample.thinking_budget=3;
        vector<int> next;
        auto logits=fp16(A({0.f,1.f,1.f,0.f}));
        sample.constrain=[](const float*,int)->int {throw Cancelled{};};
        try{
            sample.generation_window({3,4},logits,next);
            throw runtime_error("Native generation lost a sampling exception");
        }catch(const Cancelled&){
            if(!next.empty() || sample.thinking_budget!=3 || !sample.counts.empty())
                throw runtime_error("Cancelled sampling committed a row");
        }
        sample.constrain={};
        auto count=sample.generation_window({3,1},logits,next);
        if(count!=2 || next!=vector<int>{1,0} || sample.thinking_budget!=1)
            throw runtime_error("Native plan retained cancelled callback state");
    }
    check_prefix_tree();
    for(auto shape:{mx::Shape{3,4,8},mx::Shape{4,8}}){
        auto left=mx::reshape(mx::arange(shape.size()==3?96:32,mx::uint32),shape);
        shape[shape.size()-2]=2;
        auto right=mx::reshape(mx::arange(shape.size()==3?48:16,mx::uint32),shape);
        mx::eval(left,right);
        auto pack=[&](initializer_list<string> names){
            unordered_map<string,A> parts;
            for(auto& name:names) for(auto suffix:rattle::model::weight_suffixes)
                parts.emplace(name+suffix,name.starts_with("left")?left:right);
            bool routed=shape.size()==3;
            Weights::pack_projections(parts,"packed",names,routed);
            for(auto& name:names) for(auto suffix:rattle::model::weight_suffixes)
                if(parts.contains(name+suffix)==routed) throw runtime_error("Unexpected projection lifetime");
            return parts.at("packed.weight");
        };
        check("packed projections",pack({"left","right"}),mx::concatenate({left,right},-2));
        check("four packed projections",pack({"left","right","right2","left2"}),
              mx::concatenate({left,right,right,left},-2));
    }
    {
        vector<float> data(4*248320,-10.f);
        for(int i=0;i<4;i++){
            data[i*248320+2047+i]=3.f;
            data[i*248320+16384+i]=3.f;
        }
        auto logits=A(data.begin(),{4,248320},mx::float16);
        check("tied top tokens",native::top_tokens(logits),mx::argmax(logits,1));
        for(int span:{2,4}){
            vector<float> winners(4*248320/span*2);
            for(int i=0;i<4;i++) for(int id:{2047+i,16384+i}){
                int start=(i*248320+id)/span*2;
                winners[start]=3;
                winners[start+1]=id%span;
            }
            auto step=native::program::top_token(4);
            step.kernel=native::Library("#define TOP_SPAN "+to_string(span)+"\n"+top_token_source).pipeline("top_token");
            auto plan=make_shared<native::Plan>(vector<native::Dispatch>{step},initializer_list<size_t>{});
            A packed(winners.begin(),{4,248320/span,2},mx::float16);
            check("tied candidate tokens",A({4},mx::uint32,plan,{packed}),mx::argmax(logits,1));
        }
        Sampling sampling;
        auto last=rows(logits,3,4);
        if(sampling.sample(last)!=2050) throw runtime_error("Wrong greedy token");
        sampling.bias[19]=20;
        if(sampling.sample(last)!=19) throw runtime_error("Wrong biased token");
    }
    {
        constexpr int count=1025;
        vector<float> data((count+1)*2048);
        for(int i=1;i<=count;i++){
            if(i%3==0) data[i*2048]=ldexp(1.f,i%31-15);
            else if(i%3==1) for(int j=0;j<2048;j++) data[i*2048+j]=sin(i*0.3+j*0.1)*ldexp(1.f,i%30-15);
        }
        auto x=rows(A(data.begin(),{count+1,2048},mx::float16),1,count+1);
        for(float limit:{1.e-6f,1.f,0x1.55fb92p+13f}){
            auto norm=mx::sqrt(mx::sum(mx::square(fp32(x)),1,true));
            auto exponent=mx::floor(mx::log2(A(limit)/mx::maximum(norm,A(1.e-8f))));
            auto scale=mx::power(A(2.f),mx::clip(exponent,A(-24.f),A(15.f)));
            check("ANE shared scale",native::ane_scale(x,limit),scale);
        }
    }
    for(auto dtype:{mx::float16,mx::bfloat16,mx::float32}){
        auto matrix=mx::astype(mx::reshape(mx::arange(51,mx::float32),{3,17})*A(.123f),dtype);
        mx::eval(matrix);
        for(bool peft:{false,true}){
            auto original=peft?mx::transpose(matrix):matrix;
            auto left=Weights::adapter_matrix(matrix,peft);
            auto right=Weights::adapter_matrix(matrix,peft,1.317f);
            if(left.shape()!=original.shape() || left.dtype()!=dtype ||
               right.shape()!=original.shape() || right.dtype()!=mx::float32)
                throw runtime_error("Wrong LoRA projection layout");
            check("LoRA A",left,original);
            check("LoRA B",right,original*A(1.317f));
        }
    }
    {
        mt19937 random(316);
        uniform_real_distribution<float> value(-.1f,.1f);
        auto matrix=[&](int m,int n,mx::Dtype dtype){
            vector<float> data(m*n);
            for(auto& x:data) x=value(random);
            return A(data.begin(),{m,n},dtype);
        };
        for(int k:{256,512,1024,4096,8192}){
            auto a=matrix(k,16,mx::float32),b=matrix(16,256,mx::float32);
            for(int m:{1,4,257,513}){
                auto x=matrix(m,k,mx::float16);
                auto base=matrix(m,256,mx::float16);
                check("LoRA width "+to_string(k),native::lora(x,a,b,base),base+fp16(mx::matmul(mx::matmul(x,a),b)));
            }
        }
        for(auto dtype:{mx::float16,mx::bfloat16,mx::float32}){
            for(int rank:{4,16,20,24,64,128}){
                auto a=matrix(2048,rank,dtype),b=matrix(rank,512,mx::float32);
                for(int m:{1,4,129,224,225}){
                    auto x=rows(matrix(m+1,2048,mx::float16),1,m+1);
                    auto base=matrix(m,512,mx::float16);
                    auto expected=base+fp16(mx::matmul(mx::matmul(x,a),b));
                    check("LoRA rank "+to_string(rank)+" rows "+to_string(m),native::lora(x,a,b,base),expected);
                }
            }
        }
        for(auto [m,k,rank,n]:vector<array<int,4>>{
                {1,4304,1,32},{17,1152,1,256},{1,2048,7,1},{65,2048,128,32},
                {33,4304,129,256},{2049,256,256,4}}){
            auto x=matrix(m,k,mx::float16),a=matrix(k,rank,mx::float16);
            auto b=matrix(rank,n,mx::float32),base=matrix(m,n,mx::float16);
            check("LoRA extended "+to_string(rank)+" rows "+to_string(m),native::lora(x,a,b,base),
                  base+fp16(mx::matmul(mx::matmul(x,a),b)));
        }
        for(auto [m,n,k]:vector<array<int,3>>{{3,1,2048},{4,256,2048},{17,5,513},{1,4,8192}}){
            for(auto dtype:{mx::float16,mx::float32}){
                auto x=matrix(m,k,mx::float16),w=matrix(n,k,dtype),wt=mx::transpose(w);
                check("dense projection "+to_string(n),native::dense_projection(x,w),mx::matmul(x,wt));
                auto batch=mx::broadcast_to(wt,{m,k,n});
                check("dense verification "+to_string(n),native::dense_projection(x,w,true),
                      mx::squeeze(mx::matmul(mx::expand_dims(x,1),batch),1));
            }
        }
        A ids({4,2,0,4},mx::int32);
        for(auto dtype:{mx::float16,mx::float32}){
            auto dense=matrix(5,2048,dtype);
            check("dense embedding",native::embedding_rows<4>(ids,dense),
                  mx::tile(mx::take(dense,ids,0),vector<int>{1,4}));
            for(int bits:{2,3,4,5,6,8}) for(int group:{32,64,128}){
                vector<uint32_t> data(5*64*bits);
                for(auto& code:data) code=random();
                A weight(data.begin(),{5,64*bits},mx::uint32);
                auto scale=matrix(5,2048/group,dtype),bias=matrix(5,2048/group,dtype);
                auto ref=mx::take(mx::dequantize(weight,scale,bias,group,bits),ids,0);
                check("embedding "+to_string(bits)+"b g="+to_string(group),
                      native::embedding_rows<1>(ids,weight,group,bits,&scale,&bias),ref);
            }
        }
    }
    {
        vector<float> data(2048);
        for(int i=0;i<32;i++){
            for(int j=0;j<2048;j++) data[j]=sin(j*.37*i)*i;
            auto x=A(data.begin(),{1,2048},mx::float16);
            auto h=fp32(x);
            check("normalized embedding",native::normalized_embedding(x),
                  mx::reshape(h*mx::rsqrt(mx::sum(mx::square(h))+A(1e-12f)),{2048}));
            if(i<2 || i>26) continue;
            vector<int> ids(i);
            for(int j=0;j<i;j++) ids[j]=(j*59+11)%2048;
            auto selected=mx::take(x,A(ids.begin(),{i},mx::int32),1);
            check("label probabilities "+to_string(i),native::label_probabilities(x,ids),
                  mx::reshape(mx::softmax(fp32(selected),1,true),{i}));
        }
    }
    {
        mt19937 rng(309);
        auto random=[&](mx::Shape shape,mx::Dtype dtype=mx::float16){
            size_t count=1;
            for(int d:shape) count*=d;
            vector<float> data(count);
            for(auto& x:data) x=uniform_real_distribution<float>(-10,10)(rng);
            return A(data.begin(),shape,dtype);
        };
        auto rot=[](A x,A angle){
            auto halves=mx::split(fp32(x),2,-1);
            auto cos=mx::cos(angle),sin=mx::sin(angle);
            return fp16(mx::concatenate({halves[0]*cos-halves[1]*sin,halves[1]*cos+halves[0]*sin},-1));
        };
        int n=24;
        auto qkv=random({n,3456}),angle=random({1,1,n,36},mx::float32);
        auto a=mx::split(qkv,3,1);
        for(auto& x:a) x=mx::swapaxes(mx::reshape(x,{1,n,16,72}),1,2);
        auto b=native::visual_heads(qkv,angle);
        check("vision query",b[0],rot(a[0],angle));
        check("vision key",b[1],rot(a[1],angle));
        check("vision value",b[2],a[2]);
        auto x=random({n,1152}),bias=random({1152}),table=random({2304,1152});
        auto corners=mx::reshape(mx::arange(n*4,mx::int32),{n,4}),coeff=random({n,4},mx::float32);
        auto ref=x+bias+fp16(mx::sum(mx::take(table,corners,0)*mx::reshape(coeff,{n,4,1}),1));
        check("vision positions",native::visual_positions(x,bias,table,corners,coeff),ref);
        auto weight=random({1152});
        check("vision bias",native::visual_bias(x,bias),x+bias);
        check("vision residual",native::visual_bias(x,bias,&ref),ref+(x+bias));
        check("vision norm",native::visual_norm(x,weight,bias),mx::fast::layer_norm(x,weight,bias,1e-6));
        auto mlp=random({n,4304}),b1=random({4304}),f=fp32(mlp+b1);
        check("vision activation",native::visual_activation(mlp,b1),
              fp16(f*A(.5f)*(A(1.f)+mx::tanh(A(.79788456f)*f*(A(1.f)+A(.044715f)*f*f)))));
        vector<float> domain(16*4608);
        for(size_t i=0;i<65536;i++) if((i&0x7c00)!=0x7c00) domain[i]=bit_cast<_Float16>(uint16_t(i));
        A merger(domain.begin(),{16,4608},mx::float16);
        auto zero=mx::zeros({4608},mx::float16),arg=fp32(merger);
        check("vision merger finite FP16",native::visual_merger(merger,zero),
              fp16(arg*A(.5f)*(A(1.f)+mx::erf(arg*A(.70710678f)))));
        for(int count:{4,8,12,24,32,36,64,76,96,256,600}){
            auto input=[&]{return random({1,16,count,72})*halfval(.125f);};
            auto q=input(),k=input(),v=input();
            auto ref=mx::fast::scaled_dot_product_attention(q,k,v,1.f/sqrtf(72));
            check("vision attention "+to_string(count),native::visual_attention(q,k,v),
                  mx::reshape(mx::swapaxes(ref,1,2),{count,1152}));
        }
        auto text=mx::swapaxes(random({1,n,4,128}),1,2),angles=random({1,1,n,32},mx::float32);
        auto parts=mx::split(text,2,-1);
        check("multimodal rope",native::multimodal_rope(text,angles),mx::concatenate({rot(parts[0],angles),parts[1]},-1));
    }
    MemoryBudget small{1024,1000};
    if(small.prefix_limit()!=24 || MemoryBudget{1024,1025}.remaining()!=0)
        throw runtime_error("Incorrect memory headroom");
    small.check("Model load",23);
    bool rejected=false;
    try{ small.check("Model load",24); }
    catch(const invalid_argument&){ rejected=true; }
    if(!rejected) throw runtime_error("Accepted oversized allocation");
    for(auto field:{&StudioHost::gpu,&StudioHost::performance,&StudioHost::efficiency}){
        auto other=local;
        ++(other.*field);
        if(other.supported()) return 1;
    }
    local.memory/=2;
    if(local.supported()) return 1;
    local=studio_host();
    local.model.clear();
    if(local.supported()) return 1;
    local=studio_host();
    local.chip.clear();
    if(local.supported()) return 1;
    for(string prefix:{"language_model.model.","model.language_model.","language_model.","model.",""}){
        if(Weights::tensor_name(prefix+"mtp.fc_embedding.scales")!="mtp.fc_embedding.scales") return 1;
    }
    if(Weights::tensor_name("language_model.model.layers.1")!="language_model.model.layers.1") return 1;
    bool cold=argc==2 && string(argv[1])=="--cold";
    if(argc!=1 && !cold && !(argc==3 && string(argv[1])=="--model")){
        cerr<<"Usage: check-kernels [--cold | --model PATH]\n";
        return 2;
    }
    if(!cold){
        auto q=rnd({1,53,16,128},.1),v=rnd({1,53,32,128});
        auto out=gdn_update(q,q,v,mx::ones({53,32},mx::float32),
                            mx::zeros({53,32},mx::float16),mx::zeros({1,32,128,128},mx::float32));
        check("zero beta",out[0],mx::zeros_like(v));
    }
    // With unit q/k and zero initial state every lane receives the same
    // update. This also checks the two value heads sharing each key head.
    {
        auto q=mx::ones({1,1,16,128},mx::float16);
        auto v=rnd({1,1,32,128});
        auto out=gdn_update(q,q,v,mx::ones({1,32},mx::float32),
                            mx::full({1,32},halfval(.5f)),mx::zeros({1,32,128,128},mx::float32));
        check("unit query",out[0],v*halfval(64));
        check("unit key",out[1],mx::broadcast_to(mx::reshape(fp32(v)*A(.5f),{1,32,128,1}),out[1].shape()));
    }
    for(int n:{2,3,4}){
        auto q=rnd({1,n,16,128},0.1),k=rnd({1,n,16,128},.1),v=rnd({1,n,32,128});
        auto decay=mx::sigmoid(fp32(rnd({n,32}))),beta=mx::sigmoid(rnd({n,32}));
        auto state=fp32(rnd({1,32,128,128}));
        vector<A> checkpoints;
        auto out=gdn_update(q,k,v,decay,beta,state,&checkpoints);
        vector<A> expected;
        for(int i=0;i<n;i++){
            auto row=[&](A t){auto end=t.shape();auto start=end;fill(start.begin(),start.end(),0);start[1]=i;end[1]=i+1;return mx::contiguous(mx::slice(t,start,end));};
            auto result=gdn_update(row(q),row(k),row(v),row(mx::expand_dims(decay,0)),row(mx::expand_dims(beta,0)),state);
            state=result[1];expected.push_back(result[0]);
            check("state",state,i==n-1?out[1]:checkpoints.at(i));
        }
        check("y",mx::concatenate(expected,1),out[0]);
    }
    for(int n:{1,2,3,4}){
        auto qkv=rnd({n,8192}),prev=rnd({3,8192}),conv=rnd({8192,4,1});
        auto state=fp32(rnd({1,32,128,128})),z=rnd({n,4096}),weight=rnd({128});
        auto log_a=rnd({32}),bias=rnd({32}),a=rnd({n,32}),b=rnd({n,32});
        auto actual=native::recurrent(qkv,prev,conv,log_a,a,bias,b,state,z,weight);
        auto parts=gdn_inputs(qkv,prev,conv,log_a,a,bias,b);
        auto decay=parts[4],beta=parts[5];
        if(n>1) check("checkpoint decay",actual[5],decay);
        vector<A> snapshots;
        auto ref=gdn_update(parts[0],parts[1],parts[2],decay,beta,state,&snapshots);
        snapshots.push_back(ref[1]);
        auto sequence=mx::concatenate({prev,qkv},0);
        for(int keep=1;keep<=n;keep++)
            check("accepted GDN rows",native::accepted_history(prev,qkv,keep),rows(sequence,keep,keep+3));
        check("planned convolution",actual[0],parts[3]);
        vector<A> recovered;
        for(int keep=1;keep<n;keep++)
            recovered.push_back(native::recover_state(state,actual[3],decay,actual[4],keep));
        recovered.push_back(actual[1]);
        check("planned states",mx::concatenate(recovered,0),mx::concatenate(snapshots,0));
        check("planned gate",actual[2],gdn_output(ref[0],z,weight));
    }
    for(int n:{1,2,3,4,5,16,129,2048}){
        auto x=rnd({n,256},5.f);
        for(auto logits:{x,mx::zeros_like(x),mx::round(x)}){
            auto [idx,scores]=verify::route(logits);
            auto probs=mx::softmax(logits,-1,true);
            auto top=mx::slice(mx::argpartition(probs,248,1),{0,248},{n,256});
            auto selected=mx::take_along_axis(probs,top,1);
            check("expert IDs",idx,top);
            check("expert weights",scores,selected/mx::sum(selected,1,true));
        }
    }
    for(int count:{31,32,33,8192}){
        vector<uint32_t> ids;
        for(int expert:{0,1,128,255}) ids.insert(ids.end(),count+expert%3,expert);
        auto blocks=grouped_blocks(A(ids.begin(),{int(ids.size())},mx::uint32));
        mx::eval(blocks);
        int size=blocks[1].item<int>();
        if(size<1 || size>blocks[0].shape(0)) throw runtime_error("Invalid expert block count");
        vector<uint32_t> restored(ids.size(),256);
        for(int i=0;i<size;i++){
            auto block=blocks[0].data<int>()+3*i;
            int first=block[0],expert=block[1],rows=block[2];
            if(first<0 || rows<1 || rows>32 || first>int(ids.size())-rows)
                throw runtime_error("Invalid expert block range");
            for(int j=first;j<first+rows;j++){
                if(restored[j]!=256) throw runtime_error("Overlapping expert blocks");
                restored[j]=expert;
            }
        }
        if(restored!=ids) throw runtime_error("Incorrect expert block mapping");
    }
    for(int n:{1,15,16,128,2048}){
        auto pair=rnd({n,1,1024},12.f);
        auto parts=mx::split(pair,2,-1);
        auto expected=silu(parts[0])*parts[1];
        check("packed SwiGLU",native::expert_swiglu(pair),expected);
        check("shared SwiGLU",native::expert_swiglu(parts[0],parts[1]),expected);
    }
    for(int n:{1,15,16,513}){
        auto routed=rnd({n,2048}),shared=rnd({n,2048}),gate=rnd({n,1},12.f);
        auto values=mx::repeat(routed,8,0);
        auto scores=mx::full({n,8},halfval(.125f));
        auto base=mx::sum(mx::reshape(values,{n,8,2048})*mx::expand_dims(scores,2),1);
        check("shared gate",native::combine_routes({mx::contiguous(values),scores},shared,gate),base+mx::sigmoid(gate)*shared);
    }
    for(int n:{1,5,15}){
        auto scores=mx::softmax(rnd({n,8}),1,true);
        auto values=rnd({n,8,1,2048});
        auto expected=mx::sum(mx::reshape(values,{n,8,2048})*mx::expand_dims(scores,2),1);
        check("direct combine",native::combine_routes({values,scores},mx::zeros_like(expected),mx::zeros({n,1},mx::float16)),expected);
    }
    for(int n:{16,1024}){
        auto scores=mx::softmax(rnd({n,8}),1,true);
        auto idx=mx::astype(mx::abs(fp32(rnd({n*8},255.875))),mx::uint32);
        auto layout=route_permutation(idx);
        auto blocks=route_permutation<true>(idx);
        auto tokens=mx::floor_divide(mx::arange(n*8,mx::uint32),A(uint32_t(8)));
        check("block token order",mx::take(blocks[0],blocks[1],0),tokens);
        auto values=rnd({n*8,1,2048});
        check("routing",idx,mx::take(layout[2],layout[1],0));
        check("sorted",layout[2],mx::sort(idx));
        auto routed=mx::reshape(mx::take(values,layout[1],0),{n,8,2048});
        auto shared=rnd({n,2048}),gate=rnd({n,1},12.f);
        check("combine",native::combine_routes({values,scores,layout[1]},shared,gate),
              mx::sum(routed*mx::expand_dims(scores,2),1)+mx::sigmoid(gate)*shared);
    }
    for(float magnitude:{1.e-5f,.001f,.01f,.1f,1.f,10.f,100.f,50000.f}){
        for(int n:{1,3,4,64,512}){
            auto x=rnd({n,8192},magnitude),scale=fp32(rnd({4,2048}))+A(1.f);
            auto ref=mx::fast::rms_norm(mx::reshape(fp32(x),{n,4,2048}),nullopt,1e-6);
            check("grouped_norm",hc::grouped_norm(x,scale),fp16(ref*scale));
            auto wide=fp32(x)*A(1.0003f);
            auto full=mx::fast::rms_norm(mx::reshape(wide,{n,4,2048}),nullopt,1e-6);
            check("grouped FP32",hc::grouped_norm(wide,scale),fp16(full*scale));
        }
    }
    for(int n:{1,4,256}){
        auto x=rnd({n,8192}),up=rnd({n,8192}),inject=rnd({n,4}),down=rnd({n,256});
        auto [mixed,gates]=hc::combine(x,up,inject);
        check("final mix",hc::final_mix(x,up),mx::mean(mx::reshape(mx::sigmoid(up)*x,{n,4,2048}),1));
        check("mixed",mixed,mx::mean(mx::reshape(mx::sigmoid(up)*x,{n,4,2048}),1));
        check("scales",gates,mx::expand_dims(mx::sigmoid(inject*halfval(.25f))*halfval(2),2));
        if(n>3){
            vector<A> parts{rows(mixed,0,1),rows(mixed,1,n-1),rows(mixed,n-1,n)};
            check("chunk residual",native::chunk_residual(x,parts,gates),
                  x+mx::reshape(mx::expand_dims(mixed,1)*gates,x.shape()));
        }
        check("residual",native::residual(x,mixed,gates),x+mx::reshape(mx::expand_dims(mixed,1)*gates,x.shape()));
        check("activate",hc::activate(down),silu(down*halfval(.25f)));
    }
    for(int n:{1,2,3,4,9,65,2048}){
        auto log_a=rnd({32},3),a=rnd({n,32},10),bias=rnd({32}),b=rnd({n,32},12);
        auto gates=gdn_inputs(mx::zeros({n,8192},mx::float16),mx::zeros({3,8192},mx::float16),
                              mx::zeros({8192,4,1},mx::float16),log_a,a,bias,b);
        auto gate=mx::compile([](const vector<A>& x)->vector<A>{
            return {mx::exp(-mx::exp(fp32(x[0]))*mx::logaddexp(x[1]+x[2],halfval(0)))};
        },true);
        check("decay",gates[4],gate({log_a,a,bias})[0]);
        check("beta",gates[5],mx::sigmoid(b));
    }
    for(int n:{1,2,3,7,8,9,16,17,65,257,2048}){
        auto q=rnd({1,n,16,128},.1f),k=rnd({1,n,16,128},.1f),v=rnd({1,n,32,128});
        auto decay=mx::sigmoid(fp32(rnd({n,32},n==17?20.f:2.f))),beta=mx::sigmoid(rnd({n,32}));
        auto state=fp32(rnd({1,32,128,128}));
        auto ref=mx::fast::gated_delta_update(q,k,v,mx::expand_dims(decay,0),mx::expand_dims(beta,0),state);
        auto actual=native::prompt_delta(q,k,v,decay,beta,state);
        check("prompt GDN output "+to_string(n),actual[0],ref[0]);
        check("prompt GDN state "+to_string(n),actual[1],ref[1]);
    }
    for(int count:{2052,2176,65539}){
        auto x=rnd({count,128},12);
        int blocks=count/4;
        auto raw=mx::reshape(rows(x,0,blocks*4),{blocks,4,128});
        auto split_at=x.shape(0)-3;
        {
            auto cache=native::append_index(nullopt,rows(x,0,split_at),A(0),x.shape(0));
            cache=native::append_index(cache,rows(x,split_at,x.shape(0)),A(split_at),x.shape(0));
            check("QSA incremental",rows(cache,16,cache.shape(0)),native::pool_keys(x));
        }
        if(count==2052){
            auto cache=native::append_index(nullopt,rows(x,0,2051),A(0),2176);
            cache=native::append_index(cache,rows(x,0,3),A(2051),2176);
            mx::eval(cache);
            cache=native::append_index(cache,rows(x,2051,2052),A(2051),2176);
            check("QSA replace rejected block",rows(cache,16,16+blocks),native::pool_keys(x));
            auto wide=native::append_index(nullopt,rows(x,0,2050),A(0),2176);
            wide=native::append_index(wide,rows(x,0,8),A(2050),2176);
            mx::eval(wide);
            wide=native::append_index(wide,rows(x,2050,2052),A(2050),2176);
            check("QSA wide rollback",rows(wide,16,16+blocks),native::pool_keys(x));
        }
        {
            auto scale=mx::arange(1,129,mx::float32)/A(128.f);
            auto cache=native::append_index(nullopt,rows(x,0,split_at),A(0),count,&scale);
            cache=native::append_index(cache,rows(x,split_at,count),A(split_at),count,&scale);
            auto norm=native::rms(native::pool_keys(x),scale);
            auto rotated=native::rope(mx::reshape(norm,{1,1,blocks,128}),native::rope_frequencies(),A(0),4);
            check("QSA persisted RoPE",rows(cache,16,16+blocks),mx::reshape(rotated,{blocks,128}));
        }
        check("QSA pooled keys",native::pool_keys(x),fp16(mx::mean(fp32(raw),1)));
    }
    for(int n:{1,2,3,4,5,8,17,129}) for(int blocks:{513,1024,4097,16384}){
        auto q=rnd({1,4,n,128}),k=rnd({1,1,blocks,128});
        auto product=mx::matmul(fp32(q),mx::swapaxes(fp32(k),2,3));
        auto scores=mx::reshape(mx::sum(mx::maximum(product,A(0.f)),1),{n,blocks})/A(sqrtf(128));
        check("QSA scores "+to_string(n)+"x"+to_string(blocks),native::score(q,k),scores);
    }
    for(int offset:{2037,2047,2048,4097}){
        int n=24,len=offset+n,blocks=len/4;
        auto raw=mx::abs(fp32(rnd({n,blocks})));
        auto ends=mx::reshape(mx::arange(offset+1,len+1),{n,1});
        auto complete=mx::floor_divide(ends,A(4));
        auto scores=mx::where(mx::arange(blocks)<complete,raw,A(-INFINITY));
        auto top=mx::slice(mx::argpartition(scores,blocks-512,1),{0,blocks-512},{n,blocks});
        auto hits=mx::put_along_axis(mx::zeros({n,blocks+1},mx::bool_),top,A(true),1);
        auto positions=mx::arange(len);
        auto selected=mx::take(hits,mx::floor_divide(positions,A(4)),1);
        auto ref=mx::logical_and(positions<ends,mx::logical_or(selected,positions>=complete*A(4)));
        check("fused prompt mask",native::sparse_mask(raw,A(offset),len),mx::reshape(ref,{1,1,n,len}));
        check("prompt mask",native::block_mask(native::top_blocks(raw,offset,false),offset),
              mx::reshape(ref,{1,1,n,len}));
    }
    for(int offset:{2048,4095,8192,16384,64512}){
        int n=24,m=(offset+n)/4;
        auto score=mx::abs(fp32(rnd({n,m})));
        auto cutoff=mx::floor_divide(mx::reshape(mx::arange(offset+1,offset+n+1),{n,1}),A(4));
        for(auto raw:{score,mx::zeros_like(score)}){
            auto masked=mx::where(mx::arange(m)<cutoff,raw,A(-INFINITY));
            auto expected=mx::slice(mx::argpartition(masked,m-512,1),{0,m-512},{n,m});
            auto selected=native::top_blocks(raw,offset,true);
            check("radix",selected,expected);
            check("radix-set",mx::sort(selected,1),mx::sort(expected,1));
        }
    }
    for(int offset:{2048,4095,8192,16384,64512}){
        for(int n:{1,2,3,4}){
            int length=offset+n;
            auto top=mx::broadcast_to(mx::arange(512,mx::uint32),{n,512});
            int blocks=length/4;
            if(blocks>512){
                auto scores=mx::abs(fp32(rnd({n,blocks})));
                auto cutoff=mx::floor_divide(mx::reshape(mx::arange(offset+1,length+1),{n,1}),A(4));
                for(auto raw:{scores,mx::zeros_like(scores)}){
                    auto masked=mx::where(mx::arange(blocks)<cutoff,raw,A(-INFINITY));
                    auto ids=mx::slice(mx::argpartition(masked,blocks-512,1),{0,blocks-512},{n,blocks});
                    check("planned sparse mask",native::sparse_mask(raw,A(offset),length),native::block_mask(ids,offset));
                }
            }
            vector<uint8_t> expected(n*length);
            for(int i=0;i<n;i++){
                int end=offset+i+1;
                auto row=expected.begin()+i*length;
                fill(row,row+2048,1);
                fill(row+end-end%4,row+end,1);
            }
            check("decode_mask",native::block_mask(top,offset),
                  A(expected.begin(),{1,1,n,length},mx::uint8));
        }
    }
    for(int width:{128,256}){
        auto x=rnd({1,16,513,width},4),weight=fp32(rnd({width}));
        check("attention rms "+to_string(width),native::rms(x,weight),fp16(mx::fast::rms_norm(x,weight,1e-6)));
    }
    for(int n:{1,2,3,4,17,513}){
        auto query=rnd({n,8192},12),attended=rnd({1,16,n,256});
        auto scale_q=fp32(rnd({256}));
        auto unpacked=mx::transpose(mx::split(mx::reshape(query,{1,n,16,512}),2,3)[0],{0,2,1,3});
        check("packed query rms",native::rms<16,8192,512>(query,scale_q),fp16(mx::fast::rms_norm(unpacked,scale_q,1e-6)));
        A offset(2051);
        check("fused query rms rope",native::rms<16,8192,512>(query,scale_q,offset),
              native::rope(native::rms<16,8192,512>(query,scale_q),native::rope_frequencies(),offset,1));
        auto gate=mx::split(mx::reshape(query,{n,16,512}),2,2)[1];
        check("attention gate",native::attention_gate(query,attended),
              mx::reshape(mx::swapaxes(attended,1,2),{n,4096})*mx::sigmoid(mx::reshape(gate,{n,4096})));
    }
    for(int n:{1,2,3,4}){
        auto q=rnd({1,16,n,256}),k=rnd({1,2,n,256});
        auto v=mx::swapaxes(rnd({1,n,2,256}),1,2);
        check("initial sdpa "+to_string(n),native::attention(q,k,v,nullopt,n,A(0)),
              mx::fast::scaled_dot_product_attention(q,k,v,1.f/16,-1,"causal",nullopt));
    }
    for(auto [n,len]:vector<pair<int,int>>{{5,5},{8,127},{9,128},{64,64},{129,258},{258,2051},{2047,2047}}){
        auto q=rnd({1,16,n,256}),k=rnd({1,2,len,256});
        auto projection=rnd({len,512});
        auto v=mx::swapaxes(mx::reshape(projection,{1,len,2,256}),1,2);
        check("projected prompt sdpa",native::prompt_attention(q,k,projection),
              mx::fast::scaled_dot_product_attention(q,k,v,1.f/16,-1,"causal",nullopt));
        check("prompt sdpa "+to_string(n)+"x"+to_string(len),native::prompt_attention(q,k,v),
              mx::fast::scaled_dot_product_attention(q,k,v,1.f/16,-1,"causal",nullopt));
        if(n==64){
            auto mask=mx::ones({1,1,n,len},mx::bool_);
            check("noncausal prompt sdpa",native::prompt_attention(q,k,v,mask),
                  mx::fast::scaled_dot_product_attention(q,k,v,1.f/16,-1,"",mask));
        }
    }
    {
        auto q=rnd({1,16,2048,256}),k=rnd({1,2,2048,256});
        auto projection=rnd({2048,512});
        auto v=mx::swapaxes(mx::reshape(projection,{1,2048,2,256}),1,2);
        check("full prompt sdpa",native::full_prompt_attention(q,k,projection),
              mx::fast::scaled_dot_product_attention(q,k,v,1.f/16,-1,"causal",nullopt));
    }
    for(auto [n,len]:vector<pair<int,int>>{{5,128},{6,129},{7,1023},{8,1024},{5,1280},{6,1281},{7,1920},{8,1921},{8,2051}}){
        auto q=rnd({1,16,n,256},2.f);
        auto k=mx::slice(rnd({1,2,len+1,256}),{0,0,0,0},{1,2,len,256});
        auto v=mx::swapaxes(rnd({1,len,2,256}),1,2);
        check("split sdpa "+to_string(n)+"x"+to_string(len),native::split_prompt_attention(q,k,v),
              mx::fast::scaled_dot_product_attention(q,k,v,1.f/16,-1,"causal",nullopt));
    }
    for(auto [n,len]:vector<pair<int,int>>{{8,2052},{15,4096},{9,4097},{5,8193},{7,32769}}){
        auto q=rnd({1,16,n,256},2.f),k=rnd({1,2,len,256},2.f),v=rnd({1,2,len,256});
        auto scores=rnd({n,len/4});
        auto mask=native::sparse_mask(fp32(scores),A(len-n),len);
        check("fused prompt selection",mask,native::block_mask(native::top_blocks(fp32(scores),len-n,false),len-n));
        check("masked prompt sdpa "+to_string(len),native::prompt_attention(q,k,v,mask),
              mx::fast::scaled_dot_product_attention(q,k,v,1.f/16,-1,"",mask));
    }
    for(auto [n,offset]:vector<pair<int,int>>{{16,2048},{17,2051},{65,4099},{256,16384}}){
        int len=n+offset;
        auto q=rnd({1,16,n,256},2.f),k=rnd({1,2,len,256},2.f);
        auto v=mx::swapaxes(rnd({1,len,2,256}),1,2);
        auto blocks=native::top_blocks(fp32(rnd({n,len/4})),offset,true);
        auto selected=mx::reshape(blocks,{1,1,n,512});
        check("indexed sdpa "+to_string(len),native::indexed_attention(q,k,v,selected,offset),
              gabbro::attention::sparse_gqa_attention(q,k,v,selected,1.f/16,offset,72,64));
    }
    {
        auto quant_reference=[](A input){
            auto plain=mx::contiguous(input);
            mx::eval(plain);
            auto src=plain.data<_Float16>();
            vector<float> values(plain.size());
            for(size_t i=0;i<values.size();i+=32){
                float peak=0;
                for(int j=0;j<32;j++) peak=max(peak,abs(float(src[i+j])));
                float scale=_Float16(max(peak/127.f,0x1p-14f));
                for(int j=0;j<32;j++)
                    values[i+j]=clamp(nearbyintf(float(src[i+j])/scale),-127.f,127.f)*scale;
            }
            return fp16(A(values.begin(),input.shape(),mx::float32));
        };
        int len=2065;
        auto k=rnd({1,2,len,256},2.f),v=mx::swapaxes(rnd({1,len,2,256}),1,2);
        auto pk=native::pack_kv(k),pv=native::pack_kv(v);
        auto rk=quant_reference(k),rv=quant_reference(v);
        for(int n:{1,4}){
            auto q=rnd({1,16,n,256});
            auto mask=native::block_mask(mx::broadcast_to(mx::arange(512,mx::uint32),{n,512}),len-n);
            check("INT8 decode "+to_string(n),native::attention(q,pk,pv,mask,len,A(len-n)),
                  native::attention(q,rk,rv,mask,len,A(len-n)));
        }
        auto q=rnd({1,16,17,256});
        auto selected=mx::broadcast_to(mx::arange(512,mx::uint32),{1,1,17,512});
        check("INT8 indexed",native::indexed_attention(q,pk,pv,selected,2048),
              native::indexed_attention(q,rk,rv,selected,2048));
        check("INT8 prompt",native::prompt_attention(q,pk,pv),native::prompt_attention(q,rk,rv));
    }
    {
        constexpr int start=8191,len=start+3;
        auto q=rnd({1,16,3,256}),k=rnd({1,2,len,256}),v=rnd({1,2,len,256});
        auto mask=native::block_mask(mx::broadcast_to(mx::arange(512,mx::uint32),{3,512}),start);
        auto scan=[&](int i,int n){
            auto query=mx::slice(q,{0,0,i,0},{1,16,i+n,256});
            auto selected=mx::slice(mask,{0,0,i,0},{1,1,i+n,len});
            return native::attention(query,k,v,selected,start+i+n,A(start+i));
        };
        for(int i=0;i<3;){
            int n=1+native::verification_depth(start+i,2-i);
            auto batch=scan(i,n);
            for(int j=0;j<n;j++)
                check("verification partition "+to_string(i+j),
                      mx::slice(batch,{0,0,j,0},{1,16,j+1,256}),scan(i+j,1));
            i+=n;
        }
    }
    for(auto [offset,n]:vector<pair<int,int>>{{2048,4},{8256,3},{16385,4},{18431,2},{65536,2},{262141,1},{262140,4}}){
        int length=offset+n,capacity=(length+127)/128*128;
        auto q=rnd({1,16,n,256}),k=rnd({1,2,capacity,256}),v=rnd({1,2,capacity,256});
        auto scores=mx::abs(fp32(rnd({n,capacity/4})));
        vector<float> skew(scores.size());
        for(size_t i=0;i<skew.size();i++) skew[i]=i%32==0?1.f:0.f;
        for(auto raw:{scores,mx::zeros_like(scores),A(skew.begin(),scores.shape(),mx::float32)}){
            auto dense=native::sparse_mask(raw,A(offset),capacity);
            auto index=native::partition_index(raw,A(offset),capacity,native::partitions(length));
            auto compare=[&](const A& keys,const A& values){
                check("indexed decode "+to_string(length),native::attention(q,keys,values,index,length,A(offset)),
                      native::attention(q,keys,values,dense,length,A(offset)));
            };
            compare(k,v);
            compare(native::pack_kv(k),native::pack_kv(v));
        }
    }
    for(int len:{31,1023,1024,1025,2052,8193,32769,65537}){
        auto k=rnd({1,2,len,256}),v=rnd({1,2,len,256});
        for(int n:{1,2,3,4}){
            auto q=rnd({1,16,n,256});
            optional<A> mask;
            if(len>=2052) mask=native::block_mask(mx::broadcast_to(mx::arange(512,mx::uint32),{n,512}),len-n);
            check("sdpa "+to_string(len)+" x"+to_string(n),native::attention(q,k,v,mask,len,A(len-n)),
                  mx::fast::scaled_dot_product_attention(q,k,v,1.f/16,-1,mask?"":"causal",mask));
        }
    }
    for(int axis:{0,2}){
        auto shape=[&](int n){return axis?mx::Shape{1,2,n,256}:mx::Shape{n,128};};
        auto prefix=rnd(shape(2174));
        optional<A> cache=prefix;
        auto chunk=mx::slice(prefix,mx::Shape(prefix.ndim(),0),shape(129));
        auto appended=Cache::extend(cache,chunk,axis,2174,false);
        check("prompt append",appended,mx::concatenate({prefix,chunk},axis));
        auto partial=mx::slice(prefix,mx::Shape(prefix.ndim(),0),shape(2143));
        auto updated=Cache::extend(cache,chunk,axis,2143,false);
        check("prompt overwrite",updated,mx::concatenate({partial,chunk},axis));
        check("prompt snapshot",appended,mx::concatenate({prefix,chunk},axis));
        cache=prefix;
        auto draft=rnd(shape(4));
        auto initial=Cache::extend(cache,draft,axis,2174,true);
        mx::eval(initial);
        auto snapshot=*cache;
        auto replacement=rnd(shape(3));
        auto active=Cache::extend(cache,replacement,axis,2175,true);
        auto kept=mx::slice(initial,mx::Shape(initial.ndim(),0),shape(2175));
        check("rollback",active,mx::concatenate({kept,replacement},axis));
        check("snapshot",mx::slice(snapshot,mx::Shape(initial.ndim(),0),shape(2178)),mx::concatenate({prefix,draft},axis));
        auto tail=rnd(shape(1));
        check("single",Cache::extend(cache,tail,axis,2178,false),mx::concatenate({active,tail},axis));
        auto next=rnd(shape(4));
        auto left=mx::slice(active,mx::Shape(active.ndim(),0),shape(2176));
        check("page",Cache::extend(cache,next,axis,2176,true),mx::concatenate({left,next},axis));
    }
    if(argc==3){
        Weights w(argv[2]);
        for(auto& [key,format]:w.formats){
            if(!key.ends_with("packed_hc")) continue;
            auto prefix=key.substr(0,key.size()-9);
            for(string suffix:{".weight",".scales",".biases"}){
                auto& d=w.at(prefix+"input_mix_weight_down"+suffix);
                auto& j=w.at(prefix+"block_inject_weight"+suffix);
                auto& packed=w.at(key+suffix);
                if(d.data<char>()!=packed.data<char>() || j.data<char>()!=packed.data<char>()+d.nbytes())
                    throw runtime_error("HC projection view offset mismatch");
            }
        }
        for(auto& [key,scale]:w.prepared)
            check("prepared "+key,scale,fp32(w.at(key))+A(1.f));
        auto check_ane_weights=[&](initializer_list<string> keys){
            auto dense=native::ane_weights(w,keys);
            size_t offset=0;
            for(auto& key:keys){
                auto [group,bits]=w.formats.at(key);
                auto expected=mx::dequantize(w.at(key+".weight"),w.at(key+".scales"),w.at(key+".biases"),group,bits);
                mx::eval(expected);
                if(offset+expected.size()>dense.size() || expected.dtype()!=mx::float16 ||
                   memcmp(dense.data()+offset,expected.data<char>(),expected.nbytes()))
                    throw runtime_error("ANE weight mismatch: "+key);
                offset+=expected.size();
            }
            if(offset!=dense.size()) throw runtime_error("Invalid ANE weight length");
        };
        check_ane_weights({DraftProjection::name});
        check_ane_weights({"mtp.layers.0.mlp.shared_expert.gate_proj","mtp.layers.0.mlp.shared_expert.up_proj"});
        if(ane::ane_fw_events_available()){
            DraftProjection projection(w,AneMode::on);
            vector<float> data(2050*2048);
            for(size_t i=0;i<data.size();i++) data[i]=sin(i*0.017)+cos(i*0.11);
            auto x=rows(A(data.begin(),{2050,2048},mx::float16),1,2050);
            auto full=projection.project_shared(w,x,x);
            mx::eval(full);
            for(int i=0;i<2049;i+=512){
                int end=min(i+512,2049);
                auto part=rows(x,i,end);
                auto single=projection.project_shared(w,part,part);
                check("ANE shared tile "+to_string(i),rows(full,i,end),single);
            }
        }
        auto check_vision_matrix=[&](string key,initializer_list<int> rows){
            auto& wgt=w.at("vision_tower."+key+".weight");
            for(int n:rows){
                vector<float> data(size_t(n)*wgt.shape(1));
                for(size_t i=0;i<data.size();i++) data[i]=sin(i*.139f);
                A input(data.begin(),{n,wgt.shape(1)},mx::float16);
                check("vision "+key+" "+to_string(n),w.linear("vision_tower."+key,input),
                      mx::matmul(input,mx::transpose(wgt)));
            }
        };
        check_vision_matrix("blocks.0.mlp.linear_fc2",{4,32,64,68,448,452});
        check_vision_matrix("merger.linear_fc1",{1,97,112,113});
        check_vision_matrix("merger.linear_fc2",{1,32,33,256,257});
        check_ple(w);
        check_prompt_gemm();
        check_expert_projections(w);
        for(int n:{1,2,3,4,5,8,9,10,129,2048}){
            auto p=w.root+"layers.1.ple.";
            auto h=rnd({n,8192}),emb=rnd({n,2048});
            auto key=reference_projection(w,p+"key_proj",emb,n>1 && n<=4);
            auto val=reference_projection(w,p+"value_proj",emb,n>1 && n<=4);
            if(n<=4) check("PLE key",native::project(w,p+"key_proj",emb),key);
            if(n<=4) check("PLE value",native::project(w,p+"value_proj",emb),val);
            auto& qs=w.prepared.at(p+"norm_query.weight");
            auto& ks=w.prepared.at(p+"norm_key.weight");
            auto dot=mx::sum(hc::grouped_norm(h,qs)*hc::grouped_norm(key,ks),-1,true)/halfval(sqrtf(2048));
            auto g=mx::sign(dot)*mx::sqrt(mx::maximum(mx::abs(dot),halfval(1e-6)));
            auto gated=mx::reshape(mx::sigmoid(g)*mx::expand_dims(val,1),h.shape());
            check("PLE gate",native::ple_gate(h,key,val,qs,ks),gated);
            auto prefix=rnd({9,8192});
            auto& norm=w.prepared.at(p+"norm_conv.weight");
            auto& filter=w.at(p+"conv1d.weight");
            auto out=native::ple_convolution(h,gated,norm,prefix,filter,false);
            auto seq=mx::concatenate({prefix,mx::reshape(hc::grouped_norm(gated,norm),h.shape())},0);
            auto y=mx::conv1d(mx::expand_dims(seq,0),filter,1,0,3,8192);
            check("PLE history",out[1],n>4?rows(seq,n,n+9):seq);
            if(n>4 && n<=8){
                auto verify=native::ple_convolution(h,gated,norm,prefix,filter,true);
                check("PLE rollback history",verify[1],seq);
            }
            check("PLE temporal",out[0],h+(gated+silu(mx::squeeze(y,0))));
        }
        for(int n:{1,2,3,4}){
            int ids[]={248319,0,248044,813};
            A tokens(ids,{n},mx::int32);
            check("token streams",native::token_streams(w,tokens),mx::tile(reference_embedding(w,tokens),vector<int>{1,4}));
        }
        {
            Vision media(w);
            A ids({0,248053,248056,248056,248056,248056,248054,248053,248057,248057,248054,248319},mx::int32);
            auto text=native::token_streams<1>(w,ids);
            auto image=rows(text,5,9),video=rows(text,0,2);
            check("visual token embeddings",text,reference_embedding(w,ids));
            media.spans={{2,2,2,image},{8,1,2,video}};
            auto full=mx::concatenate({rows(text,0,2),image,rows(text,6,8),video,rows(text,10,12)},0);
            for(auto [lo,hi]:vector<pair<int,int>>{{0,12},{1,4},{3,5},{4,9},{9,12},{11,12}})
                check("vision streams "+to_string(lo),media.streams(rows(text,lo,hi),lo),
                      mx::tile(rows(full,lo,hi),vector<int>{1,4}));
        }
        for(int n:{5,8,9,32,33,96,97,160,161,2048,2049}){
            auto x=rnd({n,2048});
            auto& gate=w.at(w.root+"layers.0.mlp.gate.weight");
            check("prompt router "+to_string(n),native::prompt_router(x,gate),mx::matmul(x,mx::transpose(gate)));
        }
        Session text(w);
        for(int n:{1,2,3,4}){
            string p="mtp.layers.0.mlp.";
            auto x=rnd({n,2048});
            auto logits=w.linear(p+"gate",x);
            auto scores=native::prompt_router(x,w.at(p+"gate.weight"));
            check("draft router "+to_string(n),scores,logits);
            check("draft experts "+to_string(n),native::experts(w,p,x,scores),text.moe(p,x));
            auto target=w.root+"layers.0.mlp.";
            auto [routes,probs]=verify::route(scores);
            check("target after draft "+to_string(n),native::experts(w,target,x,scores),
                  verify::window(w,target,x,routes,probs,false));
        }
        for(int n:{1,2,3,4}){
            int tokens[]={813,248319,0,594};
            A ids(tokens,{n},mx::int32);
            auto h=rnd({n,8192});
            for(string p:{"mtp.layers.0.attn_hyper_connection.","mtp.layers.0.mlp_hyper_connection.","mtp.hyper_connection_mixer."}){
                bool inject=p.starts_with("mtp.layers.");
                if(!inject && n!=1) continue;
                auto ref=text.mix(p,h,inject),actual=native::draft_mix(w,p,h,inject);
                check("draft mix "+p,actual.first,ref.first);
                if(inject) check("draft scale",actual.second,ref.second);
            }
            auto token=native::token_streams<1>(w,ids);
            auto x=fp16(mx::fast::rms_norm(reference_embedding(w,ids),w.prepared.at("mtp.pre_fc_norm_embedding.weight"),1e-6));
            check("draft token norm",native::draft_norm(token,w.prepared.at("mtp.pre_fc_norm_embedding.weight")),x);
            auto wide=fp32(token)+A(.000031f);
            auto weight=w.prepared.at("mtp.pre_fc_norm_embedding.weight");
            check("draft FP32 token norm",native::draft_norm(wide,weight),fp16(mx::fast::rms_norm(wide,weight,1e-6)));
            auto state=fp16(mx::fast::rms_norm(h,w.prepared.at("mtp.pre_fc_norm_hidden.weight"),1e-6));
            check("draft hidden norm",native::draft_norm(h,w.prepared.at("mtp.pre_fc_norm_hidden.weight")),state);
            auto reference=[&](string p,const A& a){
                return reference_projection(w,p,a);
            };
            auto emb=reference("mtp.fc_embedding",x);
            auto branch=reference("mtp.fc_hidden",mx::reshape(state,{n,4,2048}));
            auto expected=mx::reshape(branch+mx::expand_dims(emb,1),h.shape());
            check("draft input",native::draft_input(w,h,token,nullptr,false),expected);
            if(n>1){
                vector<A> previous;
                for(int i=0;i<n-1;i++) previous.push_back(rows(h,i,i+1));
                check("delayed draft input",native::draft_input(w,rows(h,n-1,n),token,nullptr,false,previous),expected);
            }
        }
        {
            auto h=rnd({33,8192});
            vector<A> previous{rows(h,0,4),rows(h,4,7)};
            for(int i=7;i<32;i++) previous.push_back(rows(h,i,i+1));
            auto& norm=w.prepared.at("mtp.pre_fc_norm_hidden.weight");
            check("draft resume after backoff",native::draft_norm(rows(h,32,33),norm,previous),
                  fp16(mx::fast::rms_norm(h,norm,1e-6)));
        }
        for(int start:{31,2051}){
            Cache ref;
            ref.keys=rnd({1,2,start,256});
            ref.values=rnd({1,2,start,256});
            ref.index=native::append_index(nullopt,rnd({start,128}),A(0),start,
                &w.prepared.at("mtp.layers.0.self_attn.indexer.k_layernorm.weight"));
            auto actual=ref;
            string p="mtp.layers.0.self_attn.";
            int pos=start;
            for(int n:{1,2,3,4}){
                auto x=rnd({n,2048});
                auto expected=text.attend_range(p,x,ref,pos);
                auto y=text.draft_attention(p,x,actual,pos);
                pos+=n;
                check("draft attention "+to_string(n),y,expected);
                check("draft keys",mx::slice(*actual.keys,{0,0,0,0},{1,2,pos,256}),*ref.keys);
                check("draft values",mx::slice(*actual.values,{0,0,0,0},{1,2,pos,256}),*ref.values);
                check("draft index",rows(*actual.index,0,16+pos/4),*ref.index);
            }
        }
        {
            auto h=rnd({1,8192});
            string p="mtp.hyper_connection_mixer.";
            auto scale=mx::reshape(w.prepared.at(p+"hc_norm.weight"),{4,2048});
            auto streams=fp16(mx::fast::rms_norm(mx::reshape(fp32(h),{1,4,2048}),nullopt,1e-6)*scale);
            auto low=silu(reference_projection(w,p+"input_mix_weight_down",mx::reshape(streams,h.shape()))*halfval(.25f));
            auto gates=mx::sigmoid(reference_projection(w,p+"input_mix_weight_up",low));
            auto mixed=mx::mean(mx::reshape(gates,streams.shape())*streams,1);
            check("draft final mixer",text.mix(p,h,false).first,mixed);
            auto reference=reference_projection(w,w.head,mixed);
            auto candidates=native::coarse_selection(w,mixed);
            mx::eval(candidates);
            auto layout=candidates.data<int>();
            if(layout[0]!=0 || layout[1]!=64 || set<int>(layout+2,layout+66).size()!=64)
                throw runtime_error("Invalid coarse draft selection");
            for(int i=2;i<66;++i)
                if(layout[i]<0 || layout[i]>=248320) throw runtime_error("Invalid coarse draft ID");
            auto approx=mx::quantized_matmul(mixed,w.coarse_head[0],w.coarse_head[1],w.at(w.head+".biases"),true,64,3);
            auto selected=mx::take(approx,A(layout+2,{64},mx::int32),1);
            check("draft coarse top 64",mx::sort(selected,1),mx::sort(mx::topk(approx,64,1),1));
            auto rescored=native::draft_head(w,mixed,candidates,64);
            auto gathered=mx::take(reference,A(layout+2,{64},mx::int32),1);
            check("draft exact rescore",rescored[0],gathered);
            check("draft rescored ID",rescored[1],A({layout[2+mx::argmax(gathered,1).item<uint32_t>()]}));
            for(int prefix:{65536,81920,248320}){
                vector<int> layout{prefix,prefix};
                auto expected=rows(mx::transpose(reference),0,prefix);
                if(prefix<248320){
                    layout[1]+=8;
                    for(int i=0;i<8;i++) layout.push_back(i<2?prefix+i:248319);
                    A ids(layout.begin()+2,{8},mx::int32);
                    expected=mx::concatenate({expected,mx::take(mx::transpose(reference),ids,0)},0);
                }
                A selection(layout.begin(),{int(layout.size())},mx::int32);
                auto result=native::draft_head(w,native::draft_mix(w,"mtp.hyper_connection_mixer.",h,false).first,selection,layout[1]);
                check("draft logits",result[0],mx::transpose(expected));
                int rank=mx::argmax(expected,0).item<uint32_t>();
                int token=rank<prefix?rank:layout.at(2+rank-prefix);
                check("draft argmax",result[1],A({token}));
                check("draft embedding",native::token_streams<1>(w,result[1]),reference_embedding(w,A({token})));
            }
        }
        static const string rope_body=R"metal(
            uint i=thread_position_in_grid.x,j=i%WIDTH;
            if(j>=64){y[i]=x[i];return;}
            if(j>=32)return;
            float a=float(offset+STRIDE*((i/WIDTH)%n))*freq[j],c=metal::cos(a),s=metal::sin(a);
            float l=x[i],r=x[i+32];
            y[i]=half(l*c-r*s);y[i+32]=half(r*c+l*s);
        )metal";
        for(int width:{128,256}){
            auto x=rnd({1,4,513,width});
            for(int stride:{1,4}){
                int pos=stride==1?65535:0;
                static auto run=mx::fast::metal_kernel("text_rope",{"x","freq","offset","n"},{"y"},rope_body);
                auto freq=mx::reciprocal(mx::power(A(1e7f),mx::arange(32,mx::float32)/A(32.f)));
                check("RoPE frequencies",native::rope_frequencies(),freq);
                auto ref=run({x,freq,A(pos),A(x.shape(2))},{x.shape()},{x.dtype()},
                             {int(x.size()),1,1},{256,1,1},{{"WIDTH",width},{"STRIDE",stride}},nullopt,false,{})[0];
                check("rotate heads",text.rotate(x,pos,stride),ref);
            }
        }
        Sampling options;
        options.depth=0;
        options.limit=3;
        int emitted=0;
        auto previous=mx::set_cache_limit(128ULL<<20);
        try{
            generate(w,{813,493,1527},options,[&](int){
                if(++emitted==2) throw Cancelled{};
                return true;
            });
        }catch(const Cancelled&){}
        auto restored=mx::set_cache_limit(previous);
        if(emitted!=2 || restored!=(128ULL<<20)) throw runtime_error("Decode cache limit after cancellation");
        vector<int> prompt(64);
        iota(prompt.begin(),prompt.end(),1000);
        Session seed(w);
        for(int width:{128,256}){
            auto x=rnd({1,2,7,width});
            auto rotated=seed.rotate(x,2048,4);
            vector<A> separate;
            for(int i=0;i<7;i++){
                auto row=mx::slice(x,{0,0,i,0},{1,2,i+1,width});
                separate.push_back(seed.rotate(row,2048+4*i));
            }
            check("RoPE block positions",rotated,mx::concatenate(separate,2));
            check("RoPE passthrough",mx::slice(rotated,{0,0,0,64},{1,2,7,width}),
                  mx::slice(x,{0,0,0,64},{1,2,7,width}));
        }
        auto streams=rnd({4,8192});
        for(string name:{"layers.0.attn_hyper_connection.","layers.1.mlp_hyper_connection.","hyper_connection_mixer."}){
            bool inject=name.starts_with("layers.");
            auto batch=seed.mix(w.root+name,streams,inject);
            check(name+" reference",batch.first,hc::decode(w,w.root+name,streams,inject).first);
            for(int i=0;i<4;i++){
                auto single=seed.mix(w.root+name,rows(streams,i,i+1),inject);
                check(name+"mix",rows(batch.first,i,i+1),single.first);
                if(inject) check(name+"inject",mx::slice(batch.second,{i,0,0},{i+1,4,1}),single.second);
            }
        }
        for(int i=0;i<40;i++) for(string side:{"attn","mlp"}){
            auto p=w.root+"layers."+to_string(i)+"."+side+"_hyper_connection.";
            for(int n:{1,2,3,4}){
                auto h=rows(streams,0,n);
                auto [mixed,scale]=native::mix_layer(w,p,h);
                auto [x,gate]=hc::decode(w,p,h,true);
                auto label=p+to_string(n);
                check(label+" mix",mixed,x);
                check(label+" scale",scale,gate);
                check(label+" residual",native::residual(h,mixed,scale),h+mx::reshape(mx::expand_dims(x,1)*gate,h.shape()));
            }
        }
        for(int i=0;i<40;i++){
            auto p=w.root+"layers."+to_string(i)+".mlp.gate";
            for(int n:{1,2,3,4}){
                auto x=rows(mx::reshape(streams,{16,2048}),0,n);
                check("router logits "+to_string(i)+" x"+to_string(n),
                      native::router(x,w.at(p+".weight")),w.linear(p,x,n>1));
            }
        }
        for(int i=0;i<40;i++) if(i%4!=3){
            if(w.gdn8) for(int n:{1,2,3,4}){
                auto prefix=w.root+"layers."+to_string(i)+".linear_attn.";
                auto input=rows(mx::reshape(streams,{-1,2048}),0,n);
                auto fused=native::gdn_inputs8(w,prefix,input);
                size_t j=0;
                for(string key:{"qkv","z","a","b"}){
                    auto name=prefix+"in_proj_"+key;
                    check("fused "+name+" n="+to_string(n),fused.at(j++),reference_projection(w,name,input,n>1 && (key=="qkv" || key=="z")));
                }
            }
            for(string key:{"in_proj_qkv","in_proj_z","in_proj_a","in_proj_b","out_proj"}){
                auto name=w.root+"layers."+to_string(i)+".linear_attn."+key;
                int width=key=="out_proj"?4096:2048;
                auto input=mx::reshape(streams,{int(streams.size()/width),width});
                for(int n:{1,2,3,4}){
                    auto x=rows(input,0,n);
                    bool verify=n>1 && key!="in_proj_a" && key!="in_proj_b";
                    check(name+" n="+to_string(n),native::project(w,name,x),reference_projection(w,name,x,verify));
                }
            }
        }
        {
            Session fresh(w),explicit_zero(w);
            fresh.prompt_length=explicit_zero.prompt_length=3;
            explicit_zero.ple_state=mx::zeros({9,8192},mx::float16);
            for(int i=0;i<40;i++) if(i%4!=3){
                explicit_zero.layers[i].conv=mx::zeros({3,8192},mx::float16);
                explicit_zero.layers[i].state=mx::zeros({1,32,128,128},mx::float32);
            }
            check("initial history",fresh.forward({813,493}),explicit_zero.forward({813,493}));
            check("continued history",fresh.forward({1527}),explicit_zero.forward({1527}));
        }
        seed.prompt_length=int(prompt.size());
        mx::eval(seed.forward({prompt.begin(),prompt.end()-1}));
        mx::eval(seed.forward({prompt.back()}));
        if(seed.captures) throw runtime_error("Prefill graph captured for decode");
        auto restore=[&](Session& s){
            s.prompt_length=seed.prompt_length;
            s.offset=seed.offset;
            s.prev=seed.prev;
            s.older=seed.older;
            s.ple_state=seed.ple_state;
            copy_n(seed.layers,40,s.layers);
        };
        vector<int> ids{813,493,1527,328};
        Session single(w);
        restore(single);
        auto states=[](const Session& session){
            vector<A> values;
            for(const auto& layer:session.layers)
                if(layer.state) values.push_back(*layer.state);
            return mx::stack(values);
        };
        auto& projection=native::Head::get(w);
        auto check_head=[&](Session& session,const A& hidden){
            auto mixed=session.mix(w.root+"hyper_connection_mixer.",hidden,false).first;
            auto logits=reference_projection(w,w.head,mixed,session.verifying);
            if(hidden.shape(0)==1){
                auto h=fp32(mixed);
                check("Qwen4 embedding",native::normalized_embedding(mixed),
                      mx::reshape(h*mx::rsqrt(mx::sum(mx::square(h))+A(1e-12f)),{2048}));
                vector<int> labels{0,13,258,248319};
                auto selected=mx::take(logits,A(labels.begin(),{4},mx::int32),1);
                check("Qwen4 scores",native::label_probabilities(logits,labels),
                      mx::reshape(mx::softmax(fp32(selected),1,true),{4}));
            }
            check("session logits",session.predict(hidden,w.root),logits);
            check("standalone top tokens",native::top_tokens(session.predict(hidden,w.root)),mx::argmax(logits,1));
            auto ids=mx::argmax(logits,1);
            mx::eval(logits,ids);
            auto actual=projection.run(w,hidden);
            if(projection.logits || memcmp(ids.data<uint32_t>(),actual,ids.nbytes()))
                throw runtime_error("Native target head mismatch for "+to_string(hidden.shape(0))+" rows");
            int n=hidden.shape(0);
            for(int keep=1;n>1 && keep<=n;++keep){
                vector<int> input(n,0);
                for(int i=1;i<n;++i) input[i]=ids.data<uint32_t>()[i-1];
                if(keep<n) input[keep]^=1;
                A window(input.begin(),{n},mx::int32);
                auto verified=projection.run(w,hidden,true,&window);
                if(verified[n]!=unsigned(keep) || memcmp(ids.data<uint32_t>(),verified,ids.nbytes()))
                    throw runtime_error("GPU verification changed tokens or prefix length");
            }
            if(projection.run(w,hidden,false) || projection.ids ||
               memcmp(logits.data<uint16_t>(),projection.logits->data<uint16_t>(),logits.nbytes()))
                throw runtime_error("Sampling projection changed logits");
            auto scores=native::token_scores(*projection.logits);
            auto expected=mx::contiguous(fp32(logits));
            mx::eval(expected);
            if(memcmp(expected.data<float>(),scores.data(),expected.nbytes()))
                throw runtime_error("Native sampling scores differ");
            return logits;
        };
        vector<A> expected,saved;
        for(int id:ids){
            auto logits=check_head(single,single.forward({id}));
            expected.push_back(logits);
            saved.push_back(states(single));
        }
        if(single.model_replays!=2) throw runtime_error("Expected two full decode replays");
        for(int n:{2,3,4}){
            vector<int> window(ids.begin(),ids.begin()+n);
            for(int keep=1;keep<=n;keep++){
                Session batch(w);
                restore(batch);
                auto hidden=batch.forward(window,true);
                if(keep==1){
                    auto logits=check_head(batch,hidden);
                    check("target_logits n="+to_string(n),logits,
                          mx::concatenate(vector<A>(expected.begin(),expected.begin()+n),0));
                }
                if(batch.settle(window,keep,seed.prev)!=keep-1) throw runtime_error("Wrong accepted draft count");
                check("GDN commit "+to_string(keep)+"/"+to_string(n),states(batch),saved[keep-1]);
                if(keep<int(ids.size()))
                    check("resume logits",batch.predict(batch.forward({ids[keep]}),w.root),expected[keep]);
                if(keep<n){
                    Session branch(w),serial(w);
                    restore(branch);
                    restore(serial);
                    mx::eval(branch.forward(window,true));
                    branch.settle(window,keep,seed.prev);
                    for(int j=0;j<keep;j++) mx::eval(serial.forward({ids[j]}));
                    auto label=to_string(keep)+"/"+to_string(n);
                    if(branch.offset!=serial.offset || branch.prev!=serial.prev || branch.older!=serial.older)
                        throw runtime_error("Wrong rollback history "+label);
                    check("rollback PLE "+label,*branch.ple_state,*serial.ple_state);
                    for(int id:{350,311,402}){
                        auto actual=branch.predict(branch.forward({id}),w.root);
                        auto reference=serial.predict(serial.forward({id}),w.root);
                        check("branch logits "+label+" token "+to_string(id),actual,reference);
                    }
                    check("branch GDN "+label,states(branch),states(serial));
                }
                if(keep==1){
                    Session fresh(w);
                    restore(fresh);
                    mx::eval(fresh.forward({ids[0]}));
                    mx::eval(fresh.forward({ids[1]}));
                    reverse(window.begin(),window.end());
                    auto replayed=batch.forward(window,true);
                    auto captured=fresh.forward(window,true);
                    check("rebound attention "+to_string(n),replayed,captured);
                    batch.settle(window,1,ids[1]);
                    fresh.settle(window,1,ids[1]);
                    check("replayed rollback "+to_string(n),states(batch),states(fresh));
                    int prev=batch.prev;
                    reverse(window.begin(),window.end());
                    auto next=batch.forward(window,true);
                    auto reference=fresh.forward(window,true);
                    check("static window "+to_string(n),next,reference);
                    if(batch.model_replays!=1 || fresh.model_replays!=0)
                        throw runtime_error("Static verification did not replay against fresh capture");
                    batch.settle(window,n-1,prev);
                    fresh.settle(window,n-1,prev);
                    check("static rollback "+to_string(n),states(batch),states(fresh));
                    check("static PLE "+to_string(n),*batch.ple_state,*fresh.ple_state);
                    check("static resume "+to_string(n),batch.forward({350}),fresh.forward({350}));
                }
            }
        }
        check("first decode",seed.predict(seed.forward({ids.front()}),w.root),expected.front());
        for(int n:{1,2,3,4}){
            auto x=rnd({n,2048},1.7);
            auto name=w.root+"layers.0.mlp.";
            auto prompt_logits=w.linear(name+"gate",x);
            auto [prompt_routes,prompt_scores]=verify::route(prompt_logits);
            Session prefill(w);
            prefill.prompt_length=n;
            check("short prompt experts "+to_string(n),prefill.moe(name,x),
                  verify::window(w,name,x,prompt_routes,prompt_scores,false));
        }
        for(int n:{2,3,4}){
            auto x=rnd({n,2048},1.7);
            auto idx=mx::astype(mx::abs(fp32(rnd({n,8},255.875))),mx::uint32);
            auto scores=mx::softmax(rnd({n,8}),1,true);
            vector<uint32_t> slots;
            for(int t=0;t<n;t++)for(int j=0;j<8;j++)
                slots.push_back((j+t)%8);
            auto repeated=A(slots.begin(),{n,8},mx::uint32);
            auto name=w.root+"layers.0.mlp.";
            check("repeated_experts",verify::window(w,name,x,repeated,scores,false),
                  verify::window(w,name,x,repeated,scores,true));
            vector<float> logits(n*256,-16.0f);
            for(int t=0;t<n;t++) for(int j=0;j<8;j++) logits[t*256+slots[t*8+j]]=8-j;
            auto forced=mx::astype(A(logits.begin(),{n,256},mx::float32),mx::float16);
            auto [ids,weights]=verify::route(forced);
            check("paired experts "+to_string(n),native::experts(w,name,x,forced),
                  verify::window(w,name,x,ids,weights,false));
            Session window(w);
            window.verifying=true;
            for(int i=0;i<40;i++){
                string p=w.root+"layers."+to_string(i)+".mlp.";
                auto logits=w.linear(p+"gate",x,true);
                auto [routes,probs]=verify::route(logits);
                check("planned experts "+to_string(n)+"/"+to_string(i),native::experts(w,p,x,logits),
                      verify::window(w,p,x,routes,probs,true));
                vector<A> serial;
                for(int j=0;j<n;j++) serial.push_back(single.moe(p,rows(x,j,j+1)));
                check("router n="+to_string(n)+" layer="+to_string(i),
                      window.moe(p,x),mx::concatenate(serial,0));
                check("verify_qmm n="+to_string(n)+" layer="+to_string(i),
                      verify::window(w,p,x,idx,scores,false),
                      verify::window(w,p,x,idx,scores,true));
            }
        }
    }
    return errors?1:0;
}
#endif
