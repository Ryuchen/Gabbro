// Rattle-Metal tensor_layout.rt SHA-256 6ac7e3d66d3f367cded27dfec8ca1a71fca34a284de7d8db7669584555ad9e73
{
    const unsigned rt_args[] = {unsigned(rank), unsigned(item_bytes)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t rt1, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return extent(unsigned(rt0));
        case 1: invalid_extent(); return 0;
        case 2: set_stride(unsigned(rt0), rt1); return 0;
        case 3: set_count(rt0); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_tensor_layout, rt_args, rt_call);
}
