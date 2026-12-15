#pragma once
#include "weights.h"

inline A inkling_image(const Weights& w,const vector<uint8_t>& rgb,int height,int width){
    const int h=2*((height+39)/40),cols=2*((width+39)/40),n=h*cols;
    vector<float> pixels(n*1200),coeff(4*n),angle((n+1)*32);
    vector<int> corners(4*n);
    for(int i=0;i<n;i++){
        int y=i/(2*cols)*2+i%4/2,x=i/4%(cols/2)*2+i%2;
        for(int j=0;j<1200;j++){
            int r=y*20+j/60,c=x*20+j/3%20;
            float v=r<height && c<width?int(rgb[(r*width+c)*4+j%3]):-1;
            pixels[i*1200+j]=v*(2.f/255.f)-1.f;
        }
        float u=(y+.5f)*32/h-.5f,v=(x+.5f)*32/cols-.5f;
        for(int j=0;j<4;j++){
            int r=int(floorf(u))+j/2,c=int(floorf(v))+j%2;
            corners[i*4+j]=clamp(r,0,31)*32+clamp(c,0,31);
            coeff[i*4+j]=(1-fabsf(u-r))*(1-fabsf(v-c));
        }
        for(int j=0;j<32;j++) angle[(i+1)*32+j]=(1+(j<16?x:y))*powf(10000.f,-float(j%16)/16);
    }
    const string root="vision_tower.backbone.";
    auto bf=[](const A& x){return mx::astype(x,mx::bfloat16);};
    auto param=[&](const string& name){return w.at(root+name);};
    auto pos=mx::take(param("embeddings.position_embedding"),A(corners.begin(),{n,4},mx::int32),0);
    auto bias=mx::sum(fp32(pos)*A(coeff.begin(),{n,4,1},mx::float32),1);
    auto patches=w.linear(root+"embeddings.patch_embedding",bf(A(pixels.begin(),{n,1200},mx::float32)))+bf(bias);
    auto cls=param("embeddings.class_embedding")+param("embeddings.cls_position_embedding");
    auto norm=[&](const string& p,const A& x){
        return mx::fast::layer_norm(x,param(p+".weight"),param(p+".bias"),1e-5f);
    };
    auto gelu=[&](const A& x){
        return bf(fp32(x)*A(.5f)*(A(1.f)+mx::erf(fp32(x)*A(.707106781f))));
    };
    auto state=norm("ln_pre",mx::concatenate({mx::expand_dims(cls,0),patches},0));
    auto freq=A(angle.begin(),{n+1,1,32,1},mx::float32);
    auto cs=mx::cos(freq),sn=mx::sin(freq);
    for(int i=0;i<23;i++){
        auto p="layers."+to_string(i)+".";
        auto linear=[&](const string& key,const A& x){
            return w.linear(root+p+key,x)+param(p+key+".bias");
        };
        auto x=norm(p+"ln_1",state);
        auto head=[&](string key){
            auto a=linear("self_attn."+key+"_proj",x);
            if(key!="v"){
                auto halves=mx::split(mx::reshape(fp32(a),{n+1,16,32,2}),2,3);
                a=bf(mx::concatenate({halves[0]*cs-halves[1]*sn,halves[1]*cs+halves[0]*sn},3));
            }
            return mx::swapaxes(mx::reshape(a,{1,n+1,16,64}),1,2);
        };
        auto out=mx::fast::scaled_dot_product_attention(head("q"),head("k"),head("v"),.125f);
        state=state+param(p+"ls_1.gamma")*linear("self_attn.out_proj",mx::reshape(mx::swapaxes(out,1,2),{n+1,1024}));
        auto hidden=gelu(linear("mlp.c_fc",norm(p+"ln_2",state)));
        state=state+param(p+"ls_2.gamma")*linear("mlp.c_proj",hidden);
        if(i%4==3) mx::async_eval({state});
    }
    auto packed=mx::reshape(rows(state,1,n+1),{n/4,4096});
    auto result=w.linear("vision_tower.proj_out",gelu(w.linear("vision_tower.proj_in",packed)));
    mx::eval(result);
    return result;
}
