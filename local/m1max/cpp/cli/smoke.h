#pragma once
#include "cluster.h"
#include "child.h"

namespace cli {
namespace dist=mx::distributed;
inline int worker(){
    cout<<R"({"type":"ready","protocol_version":"1.0","pid":)"<<getpid()<<"}"<<endl;
    for(string line;getline(cin,line);){
        auto request=own(json_tokener_parse(line.c_str()));
        auto cmd=value(request.get(),"command");
        if(cmd=="ping")cout<<R"({"type":"pong","nonce":)"<<json_quote(value(request.get(),"nonce"))<<"}"<<endl;
        else if(cmd=="shutdown"){cout<<R"({"type":"stopped"})"<<endl;return 0;}
        else throw invalid_argument("Unexpected worker command");
    }
    return 1;
}
inline int rank_main(bool pipeline,int rank,string path){
    setenv("MLX_HOSTFILE",path.c_str(),1);
    setenv("MLX_RANK",to_string(rank).c_str(),1);
    auto group=dist::init(true,"ring");
    if(group.size()!=2||group.rank()!=rank)throw runtime_error("Invalid rank");
    if(!pipeline){
        auto total=dist::all_sum(A(rank+1),group,mx::Device::cpu).item<int>();
        if(total!=3)throw runtime_error("Collective sum mismatch");
        cout<<R"({"type":"collective_result","backend":"ring","size":2,"rank":)"<<rank<<",\"input\":"<<rank+1<<",\"sum\":"<<total<<"}"<<endl;
        return 0;
    }
    auto linear=[](const A& x,int width){return mx::matmul(x,mx::full({x.shape(-1),width},.01f));};
    auto norm=[](A x){return mx::fast::rms_norm(x,mx::full({8},.01f),1e-5);};
    auto ff=[&](A x){auto y=linear(norm(x),16);return x+linear(mx::square(mx::maximum(y,A(0.f))),8);};
    auto cache=mx::zeros({2,4,4});
    auto logits=mx::zeros({1,3,32});
    if(rank==1){
        auto x=mx::full({1,3,8},.01f);
        auto input=linear(norm(x),26);
        vector<A> tokens;
        auto prev=mx::zeros({1,16});
        for(int i=0;i<3;i++){
            auto row=rows(mx::reshape(input,{3,26}),i,i+1);
            auto parts=mx::split(row,mx::Shape{8,16,20,24},1);
            auto raw=mx::concatenate({parts[1],parts[2],parts[3]},1);
            auto conv=mx::split(silu((raw+prev)*A(.01f)),mx::Shape{8,12},1);
            prev=raw;
            auto dt=mx::reshape(mx::logaddexp(parts[4]+A(.01f),A(0.f)),{2,1,1});
            auto u=mx::reshape(conv[0],{2,4,1});
            cache=cache*mx::exp(-dt*mx::exp(A(.01f)))+dt*u*mx::reshape(conv[1],{1,1,4});
            auto y=mx::sum(cache*mx::reshape(conv[2],{1,1,4}),2)+mx::reshape(u,{2,4})*A(.01f);
            tokens.push_back(norm(mx::reshape(y,{1,8})*silu(parts[0])));
        }
        auto hidden=ff(x+linear(mx::reshape(mx::concatenate(tokens,0),{1,3,8}),8));
        mx::eval(dist::send(hidden,0,group,mx::Device::cpu));
        logits=dist::recv({1,3,32},mx::float32,0,group,mx::Device::cpu);
    }else{
        auto x=dist::recv({1,3,8},mx::float32,1,group,mx::Device::cpu);
        auto q=mx::transpose(mx::reshape(linear(norm(x),8),{1,3,2,4}),{0,2,1,3});
        cache=mx::stack({q,q});
        auto att=mx::fast::scaled_dot_product_attention(q,q,q,.5f,-1,"causal");
        auto hidden=ff(x+linear(mx::reshape(mx::transpose(att,{0,2,1,3}),{1,3,8}),8));
        logits=linear(norm(hidden),32);
        mx::eval(cache,dist::send(logits,1,group,mx::Device::cpu));
    }
    auto sum=mx::sum(logits);
    auto totals=dist::all_gather(mx::reshape(sum,{1}),group,mx::Device::cpu);
    mx::eval(totals);
    if(!isfinite(totals.data<float>()[0])||abs(totals.data<float>()[0]-totals.data<float>()[1])>1e-4)throw runtime_error("Pipeline checksum mismatch");
    cout<<R"({"type":"pipeline_result","model_type":"nemotron_h","size":2,"local_cache_count":1,"local_layer_count":2,"output_shape":[1,3,32],"rank":)"
        <<rank<<",\"start_layer\":"<<2-2*rank<<",\"end_layer\":"<<4-2*rank<<",\"checksum\":"<<setprecision(10)<<sum.item<float>()<<"}"<<endl;
    return 0;
}
inline int smoke(const Arguments& a){
    auto start=Clock::now();
    bool worker_test=a.action=="worker-smoke",pipeline=a.action=="pipeline-smoke";
    double timeout=positive(a.arg("timeout",worker_test?"5":pipeline?"30":"20"));
    auto result=own(json_tokener_parse("{\"ok\":true}"));
    auto obj=result.get();
    if(worker_test){
        Child child({self().string(),"--internal-worker"});
        set_json(obj,"worker_pid",to_string(child.pid));put(obj,"protocol_version","1.0");
        auto ready=child.receive("ready",timeout);
        if(num(ready.get(),"pid")!=child.pid||value(ready.get(),"protocol_version")!="1.0")throw runtime_error("Worker handshake failed");
        json_object_object_add(obj,"ready",ready.release());
        child.command("{\"command\":\"ping\",\"nonce\":\"omlx-cluster-smoke\"}\n");
        auto pong=child.receive("pong",timeout);
        if(value(pong.get(),"nonce")!="omlx-cluster-smoke")throw runtime_error("Worker nonce mismatch");
        json_object_object_add(obj,"pong",pong.release());
        child.command("{\"command\":\"shutdown\"}\n");
        json_object_object_add(obj,"stopped",child.receive("stopped",timeout).release());
        child.finish(timeout);
    }else{
        int port=0;
        for(int i=0;i<64&&!port;i++){
            int candidate=20000+arc4random_uniform(40000);
            auto first=socket(AF_INET,SOCK_STREAM,0),second=socket(AF_INET,SOCK_STREAM,0);
            sockaddr_in addr{};addr.sin_family=AF_INET;addr.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
            addr.sin_port=htons(candidate);
            if(!::bind(first,(sockaddr*)&addr,sizeof addr)){
                addr.sin_port=htons(candidate+1);
                if(!::bind(second,(sockaddr*)&addr,sizeof addr))port=candidate;
            }
            close(first);close(second);
        }
        if(!port)throw runtime_error("Cannot allocate loopback port pair");
        string file=(fs::temp_directory_path()/"omlx-ring-XXXXXX").string();
        int fd=mkstemp(file.data());
        if(fd<0)throw runtime_error(strerror(errno));
        struct Cleanup{string path;~Cleanup(){unlink(path.c_str());}} cleanup{file};
        string hosts="[[\"127.0.0.1:"+to_string(port)+"\"],[\"127.0.0.1:"+to_string(port+1)+"\"]]";
        auto n=write(fd,hosts.data(),hosts.size());close(fd);
        if(n!=ssize_t(hosts.size()))throw runtime_error("Cannot write ring configuration");
        auto type=pipeline?"pipeline_result":"collective_result";
        Child first({self().string(),"--internal-rank",type,"0",file}),second({self().string(),"--internal-rank",type,"1",file});
        auto ranks=own(json_object_new_array());
        for(Child* child:{&first,&second}){
            auto record=child->receive(type,timeout-seconds(start));
            if(num(record.get(),"rank")!=int(json_object_array_length(ranks.get()))||num(record.get(),"size")!=2)throw runtime_error("Unexpected rank result");
            json_object_array_add(ranks.get(),record.release());
        }
        first.finish(timeout-seconds(start));second.finish(timeout-seconds(start));
        json_object_object_add(obj,"ranks",ranks.release());
        put(obj,"backend","ring");set_json(obj,"rank_count","2");set_json(obj,"loopback_only","true");
        set_json(obj,"starting_port",to_string(port));
        if(pipeline)put(obj,"model_type","nemotron_h");
        else{set_json(obj,"expected_sum","3");put(obj,"mlx_version",mx::version());}
    }
    set_json(obj,"elapsed_seconds",to_string(seconds(start)));
    if(a.has("json"))cout<<pretty(obj)<<"\n";
    else{
        if(worker_test)cout<<"oMLX cluster worker smoke passed\nWorker PID:  "<<num(obj,"worker_pid")<<"\nProtocol:    1.0\n";
        else{
            cout<<(pipeline?"oMLX unequal Nemotron-H pipeline smoke passed":"oMLX local MLX collective smoke passed")<<"\nBackend:     ring (loopback only)\nRanks:       2\n";
            if(pipeline)cout<<"Checksum:    "<<value(json_object_array_get_idx(get(obj,"ranks"),0),"checksum")<<"\n";
            else cout<<"All-sum:     3\nMLX:         "<<mx::version()<<"\n";
        }
        cout<<(worker_test?"Round trip:  ":"Elapsed:     ")<<fixed<<setprecision(3)<<seconds(start)<<"s\n";
    }
    return 0;
}
}
