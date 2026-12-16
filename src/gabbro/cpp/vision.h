#pragma once
#include "weights.h"
#include "vision_ops.h"
#include "media.h"
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>
#include <array>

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
        auto dense=[&](string name,const A& x,const A* prior=nullptr){
            return native::visual_bias(weights.linear(root+name,x),param(name+".bias"),prior);
        };
        auto norm=[&](string name,const A& x){
            return native::visual_norm(x,param(name+".weight"),param(name+".bias"));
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
        if(patch.dtype()!=mx::float16) throw invalid_argument("Unexpected patch projection type");
        auto state=native::dense_projection(A(pixels.begin(),{n,1536},mx::float16),patch);
        state=native::visual_positions(state,param("patch_embed.proj.bias"),param("pos_embed.weight"),
            A(corners.begin(),{n,4},mx::int32),A(coeff.begin(),{n,4},mx::float32));
        A angle(angles.begin(),{1,1,n,36},mx::float32);
        for(int i=0;i<27;i++){
            auto p="blocks."+to_string(i)+".";
            auto qkv=native::visual_heads(dense(p+"attn.qkv",norm(p+"norm1",state)),angle);
            auto out=mx::fast::scaled_dot_product_attention(qkv[0],qkv[1],qkv[2],1.f/sqrtf(72));
            state=dense(p+"attn.proj",mx::reshape(mx::swapaxes(out,1,2),{n,1152}),&state);
            auto a=weights.linear(root+p+"mlp.linear_fc1",norm(p+"norm2",state));
            auto gelu=native::visual_activation(a,param(p+"mlp.linear_fc1.bias"));
            state=dense(p+"mlp.linear_fc2",gelu,&state);
            if(i%4==3) mx::async_eval({state});
        }
        auto merged=mx::reshape(norm("merger.norm",state),{n/4,4608});
        auto a=weights.linear(root+"merger.linear_fc1",merged);
        auto result=dense("merger.linear_fc2",native::visual_merger(a,param("merger.linear_fc1.bias")));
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
        auto render=[&](CGImageRef frame){
            vector<uint8_t> rgb(width*height*4,255);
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
    A streams(const A& text,int start) const {
        using namespace native;
        static auto kernel=vision_library().pipeline("visual_streams");
        vector<A> inputs;
        vector<Dispatch> steps;
        int cursor=start,end=start+text.shape(0);
        // Emit disjoint segments directly into all four HC streams, even
        // when a prefill chunk starts or ends inside an image.
        auto emit=[&](const A& x,int origin,int until){
            if(until==cursor) return;
            if(until<cursor || cursor<origin || until-origin>x.shape(0) ||
               x.ndim()!=2 || x.shape(1)!=2048 || x.dtype()!=mx::float16)
                throw invalid_argument("Invalid multimodal embedding span");
            size_t slot=inputs.size();
            inputs.push_back(mx::contiguous(x));
            inputs.emplace_back(initializer_list<int>{cursor-origin,cursor-start},mx::int32);
            steps.push_back({kernel,{8,size_t(until-cursor),1},{256,1,1},{in(slot),in(slot+1),out(0)}});
            cursor=until;
        };
        for(auto& span:spans){
            int lo=max(start,span.start),hi=min(end,span.start+span.w*span.h);
            if(lo>=hi) continue;
            emit(text,start,lo);
            emit(span.embeddings,span.start,hi);
        }
        emit(text,start,end);
        auto plan=make_shared<Plan>(std::move(steps),initializer_list<size_t>{});
        return A({text.shape(0),8192},mx::float16,plan,inputs);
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
        return native::multimodal_rope(x,A(angle.begin(),{n,32},mx::float32));
    }
};
