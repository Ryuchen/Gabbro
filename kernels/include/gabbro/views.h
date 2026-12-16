#pragma once
#include "commands.h"

namespace gbr {
struct View final:Primitive {
    Strides steps;
    Layout::Flags flags;
    size_t start;
    View(Strides strides,Layout::Flags layout,size_t offset):
        steps(std::move(strides)),flags(layout),start(offset){}
    const char* name()const override{return "View";}
    void eval_gpu(const Tensors& x,Tensors& y)override{
        y[0].copy_shared_buffer(x[0],steps,flags,y[0].size(),start);
    }
};
inline Tensor view(const Tensor& x,const Shape& shape,const Strides& strides,size_t offset=0){
    Layout layout(shape,x.dtype());
    for(size_t i=0;i<shape.size();i++)
        if(shape[i]>1 && layout.strides[i]!=strides[i]) layout.flags.row_contiguous=false;
    Tensor y(shape,x.dtype(),std::make_shared<View>(strides,layout.flags,offset),{x});
    y.set_layout(strides,layout.flags);
    return y;
}
inline Tensor slice(const Tensor& x,const Shape& begin,const Shape& end){
    Shape shape=x.shape();
    size_t offset=0;
    for(size_t i=0;i<shape.size();i++){
        if(begin.at(i)<0 || end.at(i)>shape[i] || begin[i]>end[i])
            throw std::out_of_range("Invalid slice");
        shape[i]=end[i]-begin[i];
        offset+=begin[i]*x.strides(i);
    }
    return view(x,shape,x.strides(),offset);
}
inline Tensors split(const Tensor& x,const Shape& cuts,int axis){
    Tensors result;
    Shape start(x.ndim(),0),end=x.shape();
    for(size_t i=0;i<=cuts.size();i++){
        end.at(axis)=i==cuts.size()?x.shape(axis):cuts[i];
        result.push_back(slice(x,start,end));
        start[axis]=end[axis];
    }
    return result;
}
inline Tensors split(const Tensor& x,int count,int axis){
    if(count<=0 || x.shape(axis)%count) throw std::invalid_argument("Uneven split");
    Shape cuts;
    for(int i=1;i<count;i++) cuts.push_back(x.shape(axis)/count*i);
    return split(x,cuts,axis);
}
inline Tensor transpose(const Tensor& x,const Shape& order){
    Shape shape;
    Strides strides;
    for(int axis:order){
        shape.push_back(x.shape(axis));
        strides.push_back(x.strides(axis));
    }
    return view(x,shape,strides);
}
struct Materialize final:Primitive {
    const char* name()const override{return "Materialize";}
    void eval_gpu(const Tensors& inputs,Tensors& outputs)override{
        auto& x=inputs[0];
        auto& y=outputs[0];
        static auto kernel=[]{
            NS::Error* error=nullptr;
            auto src=metal::string(R"msl(
            #include <metal_stdlib>
            using namespace metal;
            kernel void materialize(device const uchar* x,device uchar* y,constant uint* d,
                                    uint pos [[thread_position_in_grid]]){
                uint index=0,rem=pos;
                for(uint axis=0;axis<d[0];axis++){
                    uint size=d[3+2*axis];
                    index+=rem%size*d[4+2*axis];
                    rem/=size;
                }
                if(d[2]==0){
                    for(uint j=0;j<d[1];j++) y[pos*d[1]+j]=x[index*d[1]+j];
                }else if(d[2]==1) ((device float*)y)[pos]=float(((device const half*)x)[index]);
                else ((device half*)y)[pos]=half(((device const float*)x)[index]);
            })msl");
            auto lib=NS::TransferPtr(gpu()->newLibrary(src,nullptr,&error));
            if(!lib) throw std::runtime_error(error->localizedDescription()->utf8String());
            auto fn=NS::TransferPtr(lib->newFunction(metal::string("materialize")));
            auto pipe=NS::TransferPtr(gpu()->newComputePipelineState(fn.get(),&error));
            if(!pipe) throw std::runtime_error(error->localizedDescription()->utf8String());
            return pipe;
        }();
        y.set_data(allocator::malloc(y.nbytes()));
        if(!y.size()) return;
        std::vector<uint32_t> dims{uint32_t(x.ndim()),uint32_t(x.itemsize()),
            x.dtype()==y.dtype()?0u:x.dtype()==float16?1u:2u};
        for(int i=x.ndim();i--;){
            dims.push_back(x.shape(i));
            dims.push_back(x.strides(i));
        }
        auto& e=metal::get_command_encoder(stream());
        e.set_compute_pipeline_state(kernel.get());
        e.set_input_array(x,0);
        e.set_output_array(y,1);
        e.set_bytes(dims.data(),dims.size(),2);
        e.dispatch_threads({x.size(),1,1},{256,1,1});
    }
};
inline Tensor contiguous(const Tensor& x){
    if(x.flags().row_contiguous) return x;
    return Tensor(x.shape(),x.dtype(),std::make_shared<Materialize>(),{x});
}
inline Tensor astype(const Tensor& x,Dtype dtype){
    if(x.dtype()==dtype) return x;
    if((x.dtype()!=float16 && x.dtype()!=float32) || (dtype!=float16 && dtype!=float32))
        throw std::invalid_argument("Unsupported activation cast");
    return Tensor(x.shape(),dtype,std::make_shared<Materialize>(),{x});
}
inline Tensor reshape(const Tensor& x,Shape shape){
    int infer=-1;
    size_t length=1;
    for(int i=0;i<int(shape.size());i++){
        if(shape[i]==-1 && infer<0) infer=i;
        else if(shape[i]>0) length*=shape[i];
        else throw std::invalid_argument("Invalid reshape dimension");
    }
    if(infer>=0) shape[infer]=x.size()/length;
    Layout target(shape,x.dtype());
    if(target.count!=x.size()) throw std::invalid_argument("Incompatible reshape");
    if(shape==x.shape()) return x;
    return view(contiguous(x),shape,target.strides);
}
}
