#include "decode.h"
#include <random>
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
int main(){
    // Start with a prompt, as the server does. MLX 0.32.5 can produce
    // different single-step rounding when a short update runs first.
    auto warm=mx::fast::gated_delta_update(
        rnd({1,53,16,128},.1),rnd({1,53,16,128},.1),rnd({1,53,32,128}),
        mx::sigmoid(fp32(rnd({1,53,32}))),mx::sigmoid(rnd({1,53,32})),
        mx::zeros({1,32,128,128},mx::float32));
    mx::eval(warm);
    for(int n:{2,3,4}){
        auto q=rnd({1,n,16,128},0.1),k=rnd({1,n,16,128},.1),v=rnd({1,n,32,128});
        auto decay=mx::sigmoid(fp32(rnd({n,32}))),beta=mx::sigmoid(rnd({n,32}));
        auto state=fp32(rnd({1,32,128,128}));
        vector<A> checkpoints;
        auto out=gdn_verify(q,k,v,decay,beta,state,checkpoints);
        vector<A> expected;
        for(int i=0;i<n;i++){
            auto row=[&](A t){auto end=t.shape();auto start=end;fill(start.begin(),start.end(),0);start[1]=i;end[1]=i+1;return mx::contiguous(mx::slice(t,start,end));};
            auto result=mx::fast::gated_delta_update(row(q),row(k),row(v),row(mx::expand_dims(decay,0)),row(mx::expand_dims(beta,0)),state);
            state=result[1];expected.push_back(result[0]);
            check("state",state,i==n-1?out[1]:checkpoints.at(i));
        }
        check("y",mx::concatenate(expected,1),out[0]);
    }
    for(int n:{16,1024}){
        auto scores=mx::softmax(rnd({n,8}),1,true);
        auto idx=mx::astype(mx::abs(fp32(rnd({n*8},255.875))),mx::uint32);
        auto layout=route_permutation(idx);
        auto values=rnd({n*8,1,2048});
        check("routing",idx,mx::take(layout[0],layout[2],0));
        check("sorted",layout[0],mx::sort(idx));
        auto routed=mx::reshape(mx::take(values,layout[2],0),{n,8,2048});
        check("combine",combine_routes(values,layout[2],scores),mx::sum(routed*mx::expand_dims(scores,2),1));
    }
    for(int n:{1,4,256}){
        auto x=rnd({n,8192}),up=rnd({n,8192}),inject=rnd({n,4}),down=rnd({n,256});
        auto [mixed,gates]=hc::combine(x,up,inject);
        check("mixed",mixed,mx::mean(mx::reshape(mx::sigmoid(up)*x,{n,4,2048}),1));
        check("scales",gates,mx::expand_dims(mx::sigmoid(inject*halfval(.25f))*halfval(2),2));
        check("residual",hc::residual(x,mixed,gates),x+mx::reshape(mx::expand_dims(mixed,1)*gates,x.shape()));
        check("activate",hc::activate(down),silu(down*halfval(.25f)));
    }
    for(int offset:{16384,64512}){
        int n=24,m=(offset+n)/4;
        auto score=mx::abs(fp32(rnd({n,m})));
        auto cutoff=mx::floor_divide(mx::reshape(mx::arange(offset+1,offset+n+1),{n,1}),A(4));
        for(auto raw:{score,mx::zeros_like(score)}){
            auto masked=mx::where(mx::arange(m)<cutoff,raw,A(-INFINITY));
            auto expected=mx::slice(mx::argpartition(masked,m-512,1),{0,m-512},{n,m});
            auto selected=qsa_top_blocks(raw,offset);
            check("radix",selected,expected);
            check("radix-set",mx::sort(selected,1),mx::sort(expected,1));
        }
    }
    return errors?1:0;
}
