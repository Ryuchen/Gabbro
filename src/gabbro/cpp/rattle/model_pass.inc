// Rattle-Metal model_pass.rt SHA-256 3623a77a5aafe05325ea7c0dada864c842a770035bfad0212b9401690dba66df
{
    rattle::Slots<A, 2> rt_tensor;
    const unsigned rt_args[] = {unsigned(width), unsigned(record), unsigned(reuse), unsigned(prefetched)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: bind_graph(); return 0;
        case 1: return rt_tensor.put(0, replay_graph());
        case 2: advance_offset(); return 0;
        case 3: overlap_ple(); return 0;
        case 4: return rt_tensor.put(1, run_stack());
        case 5: count_fused(); return 0;
        case 6: save_graph(rt_tensor.get(rt0)); return 0;
        case 7: advance_offset(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_model_pass, rt_args, rt_call)));
}
