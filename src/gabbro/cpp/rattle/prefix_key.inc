// Rattle-Metal prefix_key.rt SHA-256 246ff6c94a42978e3c1c24179ee45e68b434e050ec5aefa4bc1b222335d9ff67
{
    const unsigned rt_args[] = {unsigned(n), unsigned(mtp), unsigned(stride)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: append_identity(); return 0;
        case 1: append_mode(unsigned(rt0)); return 0;
        case 2: append_tokens(rt0); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_prefix_key, rt_args, rt_call);
}
