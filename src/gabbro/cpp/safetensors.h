#pragma once
#include "memory_budget.h"
#include <bit>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <tuple>

namespace safetensors {
inline constexpr pair<string_view,gbr::Dtype> formats[]={
    {"F16",gbr::float16},{"BF16",gbr::bfloat16},{"F32",gbr::float32},{"F64",gbr::float64},
    {"U8",gbr::uint8},{"U16",gbr::uint16},{"U32",gbr::uint32},{"U64",gbr::uint64},
    {"I8",gbr::int8},{"I16",gbr::int16},{"I32",gbr::int32},{"I64",gbr::int64},{"BOOL",gbr::bool_}
};

struct Tensor {
    string name;
    gbr::Shape shape;
    gbr::Dtype dtype;
    size_t offset,bytes;
};

struct File {
    int fd;
    explicit File(const string& path,int flags):fd(open(path.c_str(),flags|O_CLOEXEC,0600)){
        if(fd<0) throw runtime_error("Cannot open "+path);
    }
    File(const File&)=delete;
    ~File(){close(fd);}
};

struct Mapping {
    const char* data;
    size_t size;
    Mapping(int fd,size_t size):size(size){
        data=static_cast<const char*>(mmap(nullptr,size,PROT_READ,MAP_PRIVATE,fd,0));
        if(data==MAP_FAILED) throw runtime_error("Cannot map PLE tables");
        madvise(const_cast<char*>(data),size,MADV_RANDOM);
    }
    ~Mapping(){munmap(const_cast<char*>(data),size);}
    Mapping(const Mapping&)=delete;
};

struct Reader {
    File file;
    size_t size;
    vector<Tensor> tensors;
    unordered_map<string,string> metadata;
    void read_at(void* dst,size_t length,size_t pos) const {
        while(length){
            auto n=pread(file.fd,dst,min(length,size_t(INT_MAX)),pos);
            if(n<0 && errno==EINTR) continue;
            if(n<=0) throw runtime_error("Incomplete safetensors data");
            dst=static_cast<char*>(dst)+n;
            length-=n;
            pos+=n;
        }
    }
    static size_t integer(J array,size_t i){
        auto v=json_object_array_get_idx(array,i);
        if(!json_object_is_type(v,json_type_int) || json_object_get_int64(v)<0)
            throw runtime_error("Invalid safetensors integer");
        return json_object_get_uint64(v);
    }
    explicit Reader(const string& path,int flags=0):file(path,O_RDONLY|O_NONBLOCK|flags){
        struct stat st{};
        if(fstat(file.fd,&st) || !S_ISREG(st.st_mode) || st.st_size<8)
            throw runtime_error("Invalid safetensors file "+path);
        size=st.st_size;
        uint64_t len;
        read_at(&len,8,0);
        if(!len || len>size-8 || len>64000000) throw runtime_error("Invalid safetensors header size");
        string header(len,' ');
        read_at(header.data(),len,8);
        unique_ptr<json_tokener,decltype(&json_tokener_free)> parser(json_tokener_new(),json_tokener_free);
        if(!parser) throw bad_alloc();
        json_tokener_set_flags(parser.get(),JSON_TOKENER_STRICT|JSON_TOKENER_VALIDATE_UTF8);
        auto root=own(json_tokener_parse_ex(parser.get(),header.data(),int(len)));
        if(header.front()!='{' || json_tokener_get_parse_end(parser.get())!=len ||
           !json_object_is_type(root.get(),json_type_object))
            throw runtime_error("Invalid safetensors header");
        // json-c overwrites duplicate object keys. Count only unquoted top-level fields.
        int depth=0,fields=0;
        bool quoted=false;
        for(size_t i=0;i<header.size();i++){
            char ch=header[i];
            if(quoted && ch=='\\') ++i;
            else if(ch=='"') quoted=!quoted;
            else if(!quoted){
                if(ch=='{') ++depth;
                if(ch=='}') --depth;
                if(ch==':' && depth==1) ++fields;
            }
        }
        if(fields!=json_object_object_length(root.get())) throw runtime_error("Duplicate tensor name");
        size_t base=8+len;
        json_object_object_foreach(root.get(),key,info){
            // MLX writes null when no metadata was supplied.
            if(!info && string_view(key)=="__metadata__") continue;
            if(!json_object_is_type(info,json_type_object)) throw runtime_error("Invalid tensor descriptor");
            if(string_view(key)=="__metadata__"){
                json_object_object_foreach(info,k,v){metadata.emplace(k,str(v));}
                continue;
            }
            auto type=str(get(info,"dtype"));
            auto format=find_if(begin(formats),end(formats),[&](auto f){return f.first==type;});
            if(format==end(formats)) throw runtime_error("Unsupported tensor dtype "+type);
            auto dims=get(info,"shape"),pos=get(info,"data_offsets");
            if(!json_object_is_type(dims,json_type_array) || !json_object_is_type(pos,json_type_array) ||
               json_object_array_length(pos)!=2) throw runtime_error("Invalid tensor layout");
            size_t lo=integer(pos,0),hi=integer(pos,1);
            if(hi<lo || hi>size-base) throw runtime_error("Invalid tensor offsets");
            Tensor t{key,{},format->second,base+lo,hi-lo};
            size_t bytes=t.dtype.size();
            for(size_t i=0;i<json_object_array_length(dims);i++){
                size_t d=integer(dims,i);
                if(d>INT_MAX || (d && bytes>SIZE_MAX/d)) throw runtime_error("Invalid tensor shape");
                t.shape.push_back(int(d));
                bytes*=d;
            }
            if(bytes!=t.bytes) throw runtime_error("Tensor size mismatch: "+t.name);
            tensors.push_back(std::move(t));
        }
        sort(tensors.begin(),tensors.end(),[](auto& a,auto& b){
            return tie(a.offset,a.bytes)<tie(b.offset,b.bytes);
        });
        for(auto& t:tensors){
            if(t.offset!=base) throw runtime_error("Overlapping or missing tensor data");
            base+=t.bytes;
        }
        if(base!=size) throw runtime_error("Unclaimed tensor data");
    }
    A read(const Tensor& t,bool convert_bf16=false) const {
        MemoryBudget::current().check("Model load",t.bytes);
        auto buffer=gbr::allocator::malloc(t.bytes);
        read_at(buffer.buffer().raw_ptr(),t.bytes,t.offset);
        auto dtype=t.dtype;
        if(convert_bf16 && dtype==gbr::bfloat16){
            auto bits=static_cast<uint16_t*>(buffer.buffer().raw_ptr());
            for(size_t i=0;i<t.bytes/2;i++){
                float value=bit_cast<float>(uint32_t(bits[i])<<16);
                bits[i]=(bits[i]&0x7fff)>0x7f80?0x7e00:bit_cast<uint16_t>(static_cast<__fp16>(value));
            }
            dtype=gbr::float16;
        }
        return A(std::move(buffer),t.shape,dtype);
    }
    unordered_map<string,A> load() const {
        unordered_map<string,A> result;
        for(auto& t:tensors) result.emplace(t.name,read(t));
        return result;
    }
};

inline void save(const string& path,const unordered_map<string,A>& arrays,
                 const unordered_map<string,string>& metadata){
    auto header=own(json_object_new_object());
    auto meta=json_object_new_object();
    json_object_object_add(header.get(),"__metadata__",meta);
    for(auto& [key,value]:metadata)
        json_object_object_add(meta,key.c_str(),json_object_new_string_len(value.data(),int(value.size())));
    vector<A> values;
    size_t offset=0;
    for(auto& [key,v]:arrays){
        auto type=find_if(begin(formats),end(formats),[&](auto f){return f.second==v.dtype();});
        if(type==end(formats) || key=="__metadata__") throw invalid_argument("Invalid cache tensor");
        auto info=json_object_new_object();
        json_object_object_add(header.get(),key.c_str(),info);
        json_object_object_add(info,"dtype",json_object_new_string(type->first.data()));
        auto shape=json_object_new_array();
        json_object_object_add(info,"shape",shape);
        for(int n:v.shape()) json_object_array_add(shape,json_object_new_int(n));
        auto offsets=json_object_new_array();
        json_object_object_add(info,"data_offsets",offsets);
        json_object_array_add(offsets,json_object_new_uint64(offset));
        offset+=v.nbytes();
        json_object_array_add(offsets,json_object_new_uint64(offset));
        values.push_back(v);
    }
    gbr::eval(values);
    string text=json_object_to_json_string_ext(header.get(),JSON_C_TO_STRING_PLAIN);
    text.resize((text.size()+7)&~size_t(7),' ');
    uint64_t len=text.size();
    unique_ptr<FILE,decltype(&fclose)> output(fopen(path.c_str(),"wbx"),fclose);
    if(!output) throw runtime_error("Cannot create cache file");
    auto emit=[&](const void* data,size_t bytes){
        if(fwrite(data,1,bytes,output.get())!=bytes) throw runtime_error("Cache write failed");
    };
    emit(&len,sizeof(len));
    emit(text.data(),len);
    for(auto& v:values){
        if(!v.size()) continue;
        // A KV snapshot can be a transposed projection or a view of a larger page.
        int rank=int(v.ndim());
        size_t run=1;
        while(rank && (v.shape(rank-1)==1 || v.strides(rank-1)==int64_t(run))){
            run*=v.shape(--rank);
        }
        auto write_rows=[&](auto&& self,int axis,int64_t index)->void{
            if(axis==rank) return emit(v.data<char>()+index*v.itemsize(),run*v.itemsize());
            for(int i=0;i<v.shape(axis);i++) self(self,axis+1,index+i*v.strides(axis));
        };
        write_rows(write_rows,0,0);
    }
    if(fclose(output.release())) throw runtime_error("Cannot close cache file");
}
}
