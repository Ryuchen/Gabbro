#pragma once
#include "weights.h"
#include "inkling_vision.h"
#include "media.h"
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>
#include <array>

inline A rotary(const A& x,const A& angle){
    auto halves=mx::split(fp32(x),2,-1);
    auto cos=mx::cos(angle),sin=mx::sin(angle);
    return fp16(mx::concatenate({halves[0]*cos-halves[1]*sin,halves[1]*cos+halves[0]*sin},-1));
}

struct Vision {
    const Weights& weights;
    struct Span { int start,h,w; A embeddings; };
    vector<Span> spans;
    vector<array<int,3>> positions;
    int next=0;
    explicit Vision(const Weights& weights):weights(weights){}

    A encode(const vector<uint8_t>& rgb,int height,int width,const vector<uint8_t>& second) const {
        int h=height/16,w=width/16,n=h*w;
        string root="vision_tower.";
        auto param=[&](string name){return weights.at(root+name);};
        auto dense=[&](string name,const A& x){
            return weights.linear(root+name,x)+param(name+".bias");
        };
        auto norm=[&](string name,const A& x){
            return mx::fast::layer_norm(x,param(name+".weight"),param(name+".bias"),1e-6);
        };
        vector<float> pixels(n*1536),angles(n*36),coeff(n*4);
        vector<int> corners(n*4);
        for(int i=0;i<n;i++){
            int y=(i/4/(w/2))*2+i%4/2,x=(i/4%(w/2))*2+i%2;
            for(int j=0;j<1536;j++){
                int yy=y*16+j/48%16,xx=x*16+j/3%16;
                pixels[i*1536+j]= (j>=768?second:rgb)[(yy*width+xx)*4+j%3]/127.5f-1.f;
            }
            float fy=47.f*y/(h-1),fx=47.f*x/(w-1);
            for(int j=0;j<4;j++){
                int yy=min(47,int(fy)+j/2),xx=min(47,int(fx)+j%2);
                corners[4*i+j]=yy*48+xx;
                float dy=fy-int(fy),dx=fx-int(fx);
                coeff[4*i+j]=(j/2?dy:1-dy)*(j%2?dx:1-dx);
            }
            for(int j=0;j<36;j++) angles[i*36+j]=(j<18?y:x)*powf(10000.f,-float(j%18)/18);
        }
        auto patch=mx::reshape(param("patch_embed.proj.weight"),{1152,1536});
        auto state=mx::matmul(fp16(A(pixels.begin(),{n,1536},mx::float32)),mx::transpose(patch));
        auto pos=mx::take(param("pos_embed.weight"),A(corners.begin(),{n,4},mx::int32),0);
        state=state+param("patch_embed.proj.bias")+fp16(mx::sum(pos*A(coeff.begin(),{n,4,1},mx::float32),1));
        A angle(angles.begin(),{1,1,n,36},mx::float32);
        for(int i=0;i<27;i++){
            auto p="blocks."+to_string(i)+".";
            auto qkv=mx::split(dense(p+"attn.qkv",norm(p+"norm1",state)),3,-1);
            for(auto& a:qkv) a=mx::swapaxes(mx::reshape(a,{1,n,16,72}),1,2);
            auto out=mx::fast::scaled_dot_product_attention(rotary(qkv[0],angle),
                       rotary(qkv[1],angle),qkv[2],1.f/sqrtf(72));
            state=state+dense(p+"attn.proj",mx::reshape(mx::swapaxes(out,1,2),{n,1152}));
            auto a=fp32(dense(p+"mlp.linear_fc1",norm(p+"norm2",state)));
            auto gelu=a*A(.5f)*(A(1.f)+mx::tanh(A(.79788456f)*a*(A(1.f)+A(.044715f)*a*a)));
            state=state+dense(p+"mlp.linear_fc2",fp16(gelu));
            if(i%4==3) mx::async_eval({state});
        }
        auto merged=mx::reshape(norm("merger.norm",state),{n/4,4608});
        auto a=fp32(dense("merger.linear_fc1",merged));
        auto result=dense("merger.linear_fc2",fp16(a*A(.5f)*(A(1.f)+mx::erf(a*A(.70710678f)))));
        mx::eval(result);
        return result;
    }
    void image(const string& bytes,vector<int>& ids){
        if(bytes.size()>server_options.image)throw invalid_argument("Image exceeds upload size");
        if(spans.size()>=4 || bytes.empty()) throw invalid_argument("Expected one to four valid images");
        auto data=CFDataCreate(nullptr,(const UInt8*)bytes.data(),bytes.size());
        auto source=CGImageSourceCreateWithData(data,nullptr);
        CFRelease(data);
        if(!source) throw invalid_argument("Cannot decode image");
        auto options=CFDictionaryCreateMutable(nullptr,0,&kCFTypeDictionaryKeyCallBacks,&kCFTypeDictionaryValueCallBacks);
        int limit=1024;
        auto number=CFNumberCreate(nullptr,kCFNumberIntType,&limit);
        CFDictionarySetValue(options,kCGImageSourceThumbnailMaxPixelSize,number);
        CFDictionarySetValue(options,kCGImageSourceCreateThumbnailFromImageAlways,kCFBooleanTrue);
        CFDictionarySetValue(options,kCGImageSourceCreateThumbnailWithTransform,kCFBooleanTrue);
        auto image=CGImageSourceCreateThumbnailAtIndex(source,0,options);
        CFRelease(number);CFRelease(options);CFRelease(source);
        if(!image) throw invalid_argument("Invalid image data");
        unique_ptr<CGImage,decltype(&CGImageRelease)> owner(image,CGImageRelease);
        append(image,nullptr,ids);
    }
    void append(CGImageRef image,CGImageRef second,vector<int>& ids){
        if(spans.size()>=8) throw invalid_argument("Too many visual inputs");
        double h=CGImageGetHeight(image),w=CGImageGetWidth(image);
        if(!w || !h || max(w/h,h/w)>32){throw invalid_argument("Invalid aspect ratio");}
        double scale=sqrt(clamp(w*h,65536.,second?262144.:1048576.)/(w*h));
        if(server_options.side)scale=min(scale,double(server_options.side)/max(w,h));
        int height=32*max(1,int(round(h*scale/32))),width=32*max(1,int(round(w*scale/32)));
        if(weights.inkling){
            height=max(1,int(round(h*min(scale,1.))));
            width=max(1,int(round(w*min(scale,1.))));
        }
        auto render=[&](CGImageRef frame){
            vector<uint8_t> rgb(width*height*4,255);
            if(weights.inkling){
                for(int y=0;y<height;y++) for(int x=0;x<width;x++)
                    fill_n(rgb.data()+(y*width+x)*4,3,(x/8+y/8)%2?153:204);
            }
            auto space=CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
            auto ctx=CGBitmapContextCreate(rgb.data(),width,height,8,width*4,space,kCGImageAlphaNoneSkipLast);
            CGColorSpaceRelease(space);
            if(!ctx) throw runtime_error("Cannot allocate bitmap");
            CGContextSetInterpolationQuality(ctx,kCGInterpolationHigh);
            CGContextDrawImage(ctx,CGRectMake(0,0,width,height),frame);
            CGContextRelease(ctx);
            return rgb;
        };
        auto rgb=render(image);
        if(weights.inkling){
            int rows=(height+39)/40,cols=(width+39)/40;
            spans.push_back({int(ids.size()),rows,cols,inkling_image(weights,rgb,height,width)});
            ids.insert(ids.end(),rows*cols,200054);
            return;
        }
        auto other=second?render(second):vector<uint8_t>{};
        ids.push_back(248053);
        spans.push_back({int(ids.size()),height/32,width/32,encode(rgb,height,width,second?other:rgb)});
        ids.insert(ids.end(),height*width/1024,second?248057:248056);
        ids.push_back(248054);
    }
    void prepare(int size){
        auto fill_text=[&](int end){
            while(int(positions.size())<end){positions.push_back({next,next,next});next++;}
        };
        for(auto& span:spans){
            fill_text(span.start);
            for(int y=0;y<span.h;y++) for(int x=0;x<span.w;x++) positions.push_back({next,next+y,next+x});
            next+=max(span.h,span.w);
        }
        fill_text(size);
    }
    A embed(const A& text,int start) const {
        auto result=text;
        for(auto& span:spans){
            int lo=max(start,span.start),hi=min(start+text.shape(0),span.start+span.w*span.h);
            if(lo<hi) result=mx::slice_update(result,rows(span.embeddings,lo-span.start,hi-span.start),
                                               {lo-start,0},{hi-start,text.shape(1)});
        }
        return result;
    }
    A rotate(const A& x,int start,int stride=1) const {
        int n=x.shape(2);
        vector<float> angle(n*32);
        for(int i=0;i<n;i++){
            int pos=start+stride*i;
            for(int j=0;j<32;j++){
                int coord=pos<int(positions.size())?positions[pos][j%3]:next+pos-int(positions.size());
                angle[i*32+j]=coord*powf(1e7f,-float(j)/32);
            }
        }
        auto parts=mx::split(x,mx::Shape{64},-1);
        auto rotated=rotary(parts[0],A(angle.begin(),{1,1,n,32},mx::float32));
        return mx::concatenate({rotated,parts[1]},-1);
    }
};
