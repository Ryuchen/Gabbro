// Rattle-Metal ple_tables.rt SHA-256 bf4ef0cd409b5ed1c04bebdb3c617d1c0f22fdc7e96b8076b876098260875b10
{
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t rt1, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: load_multipliers(unsigned(rt0)); return 0;
        case 1: load_sizes(unsigned(rt0)); return 0;
        case 2: load_offsets(unsigned(rt0)); return 0;
        case 3: return weight_bytes(unsigned(rt0));
        case 4: return scale_bytes(unsigned(rt0));
        case 5: return bias_bytes(unsigned(rt0));
        case 6: invalid_part(); return 0;
        case 7: bind_part(unsigned(rt0), rt1); return 0;
        case 8: return head_size(unsigned(rt0));
        case 9: return head_offset(unsigned(rt0));
        case 10: invalid_head(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_ple_tables, nullptr, rt_call);
}
