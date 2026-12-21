// Rattle-Metal prefix_prune.rt SHA-256 ac73540bdf81ce5af7ed2533f0153317b24b0fb4a1905896f38f01f0fca92f5b
{
    const unsigned rt_args[] = {unsigned(count)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return cache_usage();
        case 1: return disk_limit();
        case 2: order_files(); return 0;
        case 3: return remove_file(unsigned(rt0));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_prefix_prune, rt_args, rt_call);
}
