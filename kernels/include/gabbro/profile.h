extern "C" const char* kernelname(void*);
inline int traceStep=0;
inline bool sampled=false;
inline uint64_t started;
inline void begin_step(int step,bool sample){
    traceStep=step;
    sampled=sample;
    started=clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
}
inline std::vector<NS::SharedPtr<MTL::CounterSampleBuffer>> counters;
inline std::vector<std::string> ops;
inline MTL::ComputePassDescriptor* stage(MTL::ComputePipelineState* p){
    size_t idx=ops.size()/2048;
    if(idx==counters.size()){
        NS::Error* err=nullptr;
        auto d=NS::TransferPtr(MTL::CounterSampleBufferDescriptor::alloc()->init());
        auto sets=gpu()->counterSets();
        for(size_t i=0;i<sets->count();i++){
            auto set=sets->object<MTL::CounterSet>(i);
            if(set->name()->isEqualToString(MTL::CommonCounterSetTimestamp)) d->setCounterSet(set);
        }
        if(!d->counterSet()) throw std::runtime_error("Missing Metal timestamps");
        d->setStorageMode(MTL::StorageModeShared);
        d->setSampleCount(4096);
        counters.push_back(NS::TransferPtr(gpu()->newCounterSampleBuffer(d.get(),&err)));
        if(!counters.back()) throw std::runtime_error(err->localizedDescription()->utf8String());
    }
    auto d=MTL::ComputePassDescriptor::computePassDescriptor();
    auto a=d->sampleBufferAttachments()->object(0);
    if(ops.size()>=32768) throw std::runtime_error("counter capacity");
    a->setSampleBuffer(counters[idx].get());
    a->setStartOfEncoderSampleIndex(2*(ops.size()%2048));
    a->setEndOfEncoderSampleIndex(2*(ops.size()%2048)+1);
    ops.emplace_back(kernelname(p));
    return d;
}
inline void resolveTimes(){
    auto elapsed=clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW)-started;
    fprintf(stderr,"wall %d %llu %d\n",traceStep,elapsed,int(sampled));
    auto step=traceStep;
    traceStep=0;
    sampled=false;
    if(ops.empty()) return;
    auto pool=NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    for(size_t i=0;i<ops.size();i+=2048){
        size_t n=std::min<size_t>(2048,ops.size()-i);
        auto data=counters[i/2048]->resolveCounterRange(NS::Range::Make(0,n*2));
        if(!data || data->length()!=16*n) throw std::runtime_error("timestamp size");
        auto v=(const uint64_t*)CFDataGetBytePtr((CFDataRef)data);
        for(size_t j=0;j<n;j++)fprintf(stderr,"op %d %llu %llu %s\n",step,v[2*j],v[2*j+1],ops[i+j].c_str());
    }
    ops.clear();
}
