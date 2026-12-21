// Rattle-Metal buffer_acquire.rt SHA-256 4904baa4a3483b0f68d0cf63d19a795f6c073572659854a4bcce652d292a7bad
{
    const unsigned rt_args[] = {unsigned(available)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: reuse_buffer(); return 0;
        case 1: new_buffer(); return 0;
        case 2: return activate_buffer();
        case 3: return peak_bytes();
        case 4: update_peak(rt0); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_buffer_acquire, rt_args, rt_call);
}
