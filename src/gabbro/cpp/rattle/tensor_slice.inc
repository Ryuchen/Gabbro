// Rattle-Metal tensor_slice.rt SHA-256 94c26d0a34616ef9ae51fe6ce2f5e4e56eb2d847de151d976e86789e8e341ffd
{
    const unsigned rt_args[] = {unsigned(rank)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t rt1, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return slice_begin(unsigned(rt0));
        case 1: return slice_end(unsigned(rt0));
        case 2: return extent(unsigned(rt0));
        case 3: invalid_slice(); return 0;
        case 4: set_extent(unsigned(rt0), unsigned(rt1)); return 0;
        case 5: return axis_stride(unsigned(rt0));
        case 6: set_offset(rt0); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_tensor_slice, rt_args, rt_call);
}
