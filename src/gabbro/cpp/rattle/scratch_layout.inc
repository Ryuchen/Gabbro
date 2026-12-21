// Rattle-Metal scratch_layout.rt SHA-256 29ed05bf814c5f9a12665d0e7058fc7e3358497f8f8f32f6b50e564f0eca4ac9
{
    const unsigned rt_args[] = {unsigned(count)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return start_bytes();
        case 1: return byte_limit();
        case 2: layout_overflow(); return 0;
        case 3: return region_size(unsigned(rt0));
        case 4: layout_overflow(); return 0;
        case 5: bind_region(rt0); return 0;
        case 6: total_bytes(rt0); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_scratch_layout, rt_args, rt_call);
}
