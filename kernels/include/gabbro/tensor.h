#pragma once
#include "storage.h"
#include <cstring>
#include <numeric>
#include <type_traits>

namespace gbr {
using Shape=std::vector<int>;
using Strides=std::vector<int64_t>;
using float16_t=_Float16;
struct bfloat16_t {
    uint16_t bits;
    operator float()const{return std::bit_cast<float>(uint32_t(bits)<<16);}
};
struct Dtype {
    enum Code {Bool,U8,I8,U16,I16,F16,BF16,U32,I32,F32,U64,I64,F64};
    Code code;
    constexpr operator Code()const{return code;}
    constexpr size_t size()const{return code<=I8?1:code<=BF16?2:code<=F32?4:8;}
};
inline constexpr Dtype bool_{Dtype::Bool},uint8{Dtype::U8},int8{Dtype::I8},
    uint16{Dtype::U16},int16{Dtype::I16},float16{Dtype::F16},bfloat16{Dtype::BF16},
    uint32{Dtype::U32},int32{Dtype::I32},float32{Dtype::F32},
    uint64{Dtype::U64},int64{Dtype::I64},float64{Dtype::F64};
enum class Device {gpu};
struct Stream {
    Device device=Device::gpu;
    int index=0;
    auto operator<=>(const Stream&)const=default;
};
inline Stream default_stream(Device device){return {device};}
class Tensor;
using Tensors=std::vector<Tensor>;
struct Primitive {
    Stream queue;
    explicit Primitive(Stream stream={}):queue(stream){}
    virtual ~Primitive()=default;
    Stream stream()const{return queue;}
    virtual const char* name()const=0;
    virtual void eval_gpu(const Tensors&,Tensors&)=0;
    virtual void eval_cpu(const Tensors&,Tensors&){throw std::logic_error("Metal required");}
    virtual bool is_equivalent(const Primitive&)const{return false;}
};

struct Layout {
    struct Flags {bool row_contiguous=true;};
    Shape shape;
    Strides strides;
    Dtype type;
    size_t count=1,offset=0;
    Flags flags;
    allocator::Buffer storage;
    std::shared_ptr<const Layout> activation;
    Layout(Shape dims,Dtype dtype):shape(std::move(dims)),strides(shape.size()),type(dtype){
        for(size_t i=shape.size();i--;){
            if(shape[i]<0 || (shape[i] && count>SIZE_MAX/size_t(shape[i])/type.size()))
                throw std::length_error("Invalid tensor extent");
            strides[i]=count;
            count*=shape[i];
        }
    }
};
class Tensor {
    struct Node {
        Tensors inputs;
        std::shared_ptr<Primitive> op;
        std::vector<Layout> slots;
        Node(std::shared_ptr<Primitive> p,Tensors args):inputs(std::move(args)),op(std::move(p)){}
    };
    std::shared_ptr<Node> node;
    size_t index=0;
    Tensor(std::shared_ptr<Node> owner,size_t i):node(std::move(owner)),index(i){}
    Layout& slot()const{return node->slots[index];}
public:
    enum class Status {unscheduled,available};
    Tensor(Shape shape,Dtype type,std::shared_ptr<Primitive> p,Tensors args):
        node(std::make_shared<Node>(std::move(p),std::move(args))){
        node->slots.emplace_back(std::move(shape),type);
    }
    Tensor(allocator::Buffer storage,Shape shape,Dtype dtype):
        Tensor(std::move(shape),dtype,nullptr,{}){set_data(std::move(storage));}
    static Tensors make_arrays(const std::vector<Shape>& shapes,const std::vector<Dtype>& types,
                               std::shared_ptr<Primitive> op,Tensors inputs){
        auto owner=std::make_shared<Node>(std::move(op),std::move(inputs));
        for(size_t i=0;i<shapes.size();i++) owner->slots.emplace_back(shapes[i],types.at(i));
        return Tensor(owner,0).outputs();
    }
    template<class Iterator>
    Tensor(Iterator first,Shape shape,Dtype type):Tensor(std::move(shape),type,nullptr,{}){
        set_data(allocator::malloc(nbytes()));
        using T=typename std::iterator_traits<Iterator>::value_type;
        if constexpr(std::is_same_v<T,float>){
            if(type==float16){
                auto dst=data<_Float16>();
                for(size_t i=0;i<size();i++) dst[i]=_Float16(*first++);
                return;
            }
        }
        if(sizeof(T)!=itemsize()) throw std::invalid_argument("Tensor data width mismatch");
        if(size()) std::memcpy(data<char>(),std::to_address(first),nbytes());
    }
    Tensor(std::initializer_list<float> data,Shape dims,Dtype type):Tensor(data.begin(),std::move(dims),type){}
    explicit Tensor(int v,Dtype type=int32):Tensor(&v,{},type){}
    explicit Tensor(float v,Dtype type=float32):Tensor(&v,{},type){}
    Tensor(std::initializer_list<int> data,Dtype type=int32):Tensor(data.begin(),{int(data.size())},type){}
    Tensor(std::initializer_list<float> data,Dtype type=float32):Tensor(data.begin(),{int(data.size())},type){}
    int ndim()const{return int(shape().size());}
    const Shape& shape()const{return slot().shape;}
    int shape(int axis)const{return shape().at(axis<0?axis+ndim():axis);}
    const Strides& strides()const{return slot().strides;}
    int64_t strides(int axis)const{return strides().at(axis<0?axis+ndim():axis);}
    const Layout::Flags& flags()const{return slot().flags;}
    size_t size()const{return slot().count;}
    Dtype dtype()const{return slot().type;}
    size_t itemsize()const{return dtype().size();}
    size_t nbytes()const{return size()*itemsize();}
    size_t offset()const{return slot().offset;}
    const allocator::Buffer& buffer()const{return slot().storage;}
    void set_data(allocator::Buffer storage){
        if(nbytes()>storage.metal()->length()) throw std::length_error("Metal tensor exceeds allocation");
        slot().storage=std::move(storage);
    }
    template<class T> T* data()const{
        return reinterpret_cast<T*>(static_cast<char*>(buffer().raw_ptr())+offset());
    }
    template<class T> T item()const;
    void copy_shared_buffer(const Tensor& src,const Strides& steps,Layout::Flags flags,size_t,size_t start=0){
        slot().strides=steps;
        slot().flags=flags;
        slot().offset=src.offset()+start*itemsize();
        slot().storage=src.buffer();
        slot().activation=src.slot().activation;
    }
    void copy_shared_buffer(const Tensor& src){copy_shared_buffer(src,src.strides(),src.flags(),src.size());}
    friend bool borrow_activation(Tensor& dst,const Tensor& source){
        // Views keep the slot alive. Command buffers pin only the allocation,
        // so later dispatches on the same serial queue may reuse a dead slot.
        if(source.node.use_count()!=1) return false;
        dst.copy_shared_buffer(source);
        dst.slot().activation={source.node,&source.slot()};
        return true;
    }
    bool is_donatable()const{return node.use_count()==1 && buffer().allocation.use_count()==1;}
    uintptr_t id()const{return reinterpret_cast<uintptr_t>(&slot());}
    bool has_primitive()const{return bool(node->op);}
    Status status()const{return has_primitive()?Status::unscheduled:Status::available;}
    const auto& primitive_ptr()const{return node->op;}
    const Tensors& inputs()const{return node->inputs;}
    Tensors outputs()const{
        Tensors result;
        for(size_t i=0;i<node->slots.size();i++) result.push_back(Tensor(node,i));
        return result;
    }
    void set_layout(Strides strides,Layout::Flags flags){
        slot().strides=std::move(strides);
        slot().flags=flags;
    }
    void encode()const{
        auto values=outputs();
        node->op->eval_gpu(node->inputs,values);
        node->inputs.clear();
        node->op.reset();
    }
};
}
