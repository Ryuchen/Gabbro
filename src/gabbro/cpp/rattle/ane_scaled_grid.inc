// Rattle-Metal ane_scaled_grid.rt SHA-256 c882bf8da78c768f6423c38115f1819ee25928d2dc7ea483d542c3cb26ef4b67
{
    const unsigned rt_args[] = {unsigned(first), unsigned(launch), unsigned(channels), unsigned(width)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t rt1, uint64_t rt2, uint64_t rt3, uint64_t rt4, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: reuse_output(); return 0;
        case 1: allocate_output(); return 0;
        case 2: pack_scaled(rt0); return 0;
        case 3: scaled_grid(rt0, unsigned(rt1), unsigned(rt2), unsigned(rt3), unsigned(rt4)); return 0;
        case 4: submit_scaled(); return 0;
        case 5: unpack_scaled(rt0); return 0;
        case 6: scaled_grid(rt0, unsigned(rt1), unsigned(rt2), unsigned(rt3), unsigned(rt4)); return 0;
        case 7: finish_scaled(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_ane_scaled_grid, rt_args, rt_call);
}
