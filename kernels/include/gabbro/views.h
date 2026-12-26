#pragma once
#include "commands.h"
#include "rattle/decode.h"
#include <limits>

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
    auto contiguous=[&]{
        auto rank=shape.size();
        auto dimension=[&](unsigned i){return shape[i];};
        auto canonical_stride=[&](unsigned i){return layout.strides[i];};
        auto view_stride=[&](unsigned i){return strides.at(i);};
#include "rattle/tensor_view.inc"
    };
    layout.flags.row_contiguous=contiguous();
    Tensor y(shape,x.dtype(),std::make_shared<View>(strides,layout.flags,offset),{x});
    y.set_layout(strides,layout.flags);
    return y;
}
inline Tensor slice(const Tensor& x,const Shape& begin,const Shape& end){
    Shape shape=x.shape();
    size_t offset=0;
    auto rank=shape.size();
    auto slice_begin=[&](unsigned i){return begin.at(i);};
    auto extent=[&](unsigned i){return shape[i];};
    auto invalid_slice=[]{throw std::out_of_range("Invalid slice");};
    auto slice_end=[&](unsigned i){return end.at(i);};
    auto axis_stride=[&](unsigned i){return x.strides(i);};
    auto set_extent=[&](unsigned i,unsigned n){shape[i]=n;};
    auto set_offset=[&](size_t n){offset=n;};
#include "rattle/tensor_slice.inc"
    return view(x,shape,x.strides(),offset);
}
inline Tensors split_ranges(const Tensor& x,const Shape& cuts,int axis,size_t count,bool equal){
    Tensors result;
    Shape start(x.ndim(),0),end=x.shape();
    int width=x.shape(axis);
    auto cut=[&](unsigned i){return cuts.at(i);};
    auto invalid_slice=[]{throw std::out_of_range("Invalid slice");};
    auto uneven_split=[]{throw std::invalid_argument("Uneven split");};
    auto take_slice=[&](int first,int last){
        start.at(axis)=first;
        end.at(axis)=last;
        result.push_back(slice(x,start,end));
    };
#include "rattle/tensor_split.inc"
    return result;
}
inline Tensors split(const Tensor& x,const Shape& cuts,int axis){
    return split_ranges(x,cuts,axis,cuts.size()+1,false);
}
inline Tensors split(const Tensor& x,int count,int axis){
    return split_ranges(x,{},axis,count,true);
}
inline Tensor transpose(const Tensor& x,const Shape& order){
    Shape shape;
    Strides strides;
    auto rank=order.size();
    auto axis_at=[&](unsigned i){return order[i];};
    auto append_axis=[&](int axis){
        shape.push_back(x.shape(axis));
        strides.push_back(x.strides(axis));
    };
#include "rattle/tensor_transpose.inc"
    return view(x,shape,strides);
}
struct Materialize final:Primitive {
    const char* name()const override{return "Materialize";}
    void eval_gpu(const Tensors& inputs,Tensors& outputs)override{
        auto& y=outputs[0];
        allocate_activation(metal::get_command_encoder(stream()),y);
        size_t offset=0;
        for(const auto& x:inputs){
            copy(x,y,offset);
            offset+=x.nbytes();
        }
    }
    void copy(const Tensor& x,Tensor& y,size_t offset){
        static auto kernel=[]{
            NS::Error* error=nullptr;
            auto src=metal::string(rattle::msl::materialize);
            auto lib=NS::TransferPtr(gpu()->newLibrary(src,nullptr,&error));
            if(!lib) throw std::runtime_error(error->localizedDescription()->utf8String());
            auto fn=NS::TransferPtr(lib->newFunction(metal::string(rattle::msl::entry::materialize)));
            auto pipe=NS::TransferPtr(gpu()->newComputePipelineState(fn.get(),&error));
            if(!pipe) throw std::runtime_error(error->localizedDescription()->utf8String());
            return pipe;
        }();
        bool empty=x.size()==0;
        bool same=x.dtype()==y.dtype(),half_input=x.dtype()==float16;
        bool linear=same && x.flags().row_contiguous;
        int rank=linear?0:x.ndim();
        std::vector<uint32_t> dims{uint32_t(rank),uint32_t(x.itemsize())};
        auto conversion=[&](unsigned mode){dims.push_back(mode);};
        auto append_axis=[&](unsigned i){
            dims.push_back(x.shape(i));
            dims.push_back(x.strides(i));
        };
        auto copy_grid=[&](size_t threads,unsigned src,unsigned dst,unsigned layout){
            auto& e=metal::get_command_encoder(stream());
            e.set_compute_pipeline_state(kernel.get());
            e.set_input_array(x,src);
            e.set_output_array(y,dst,offset);
            e.set_bytes(dims.data(),dims.size(),layout);
            e.dispatch_threads({linear?x.nbytes():x.size(),1,1},{threads,1,1});
        };
#include "rattle/materialize_layout.inc"
    }
};
inline Tensor concatenate(const Tensors& inputs,int axis){
    auto shape=inputs.at(0).shape();
    auto dtype=inputs[0].dtype();
    shape[0]=0;
    for(auto& x:inputs){
        if(axis!=0 || x.ndim()!=2 || x.shape(1)!=shape[1] || x.dtype()!=dtype)
            throw std::invalid_argument("Incompatible packed rows");
        shape[0]+=x.shape(0);
    }
    return Tensor(shape,dtype,std::make_shared<Materialize>(),inputs);
}
inline Tensor convert(const Tensor& x,Dtype dtype,bool copy){
    auto source=x.dtype().code,target=dtype.code;
    constexpr auto half=Dtype::F16,single=Dtype::F32;
    bool contiguous=x.flags().row_contiguous,same=source==target;
    auto invalid_cast=[]{throw std::invalid_argument("Unsupported activation cast");};
    auto original=[&]{return x;};
    auto materialize=[&]{return Tensor(x.shape(),dtype,std::make_shared<Materialize>(),{x});};
#include "rattle/tensor_conversion.inc"
}
inline Tensor contiguous(const Tensor& x){return convert(x,x.dtype(),true);}
inline Tensor astype(const Tensor& x,Dtype dtype){return convert(x,dtype,false);}
inline Tensor reshape(const Tensor& x,Shape shape){
    auto rank=shape.size();
    auto elements=[&]{return x.size();};
    auto invalid_shape=[]{throw std::invalid_argument("Invalid reshape dimension");};
    auto dimension=[&](unsigned i){return shape[i];};
    auto infer_axis=[&](unsigned i,size_t n){shape[i]=int(n);};
    auto incompatible=[]{throw std::invalid_argument("Incompatible reshape");};
    auto same_shape=[&]{return shape==x.shape();};
    auto reuse=[&]{
#include "rattle/tensor_reshape.inc"
    };
    if(reuse()) return x;
    Layout target(shape,x.dtype());
    return view(contiguous(x),shape,target.strides);
}
}
