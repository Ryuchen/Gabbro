// Rattle-Metal ane_transfers.rt SHA-256 d997baed184b0d48248db76184876e063219aa5acf6b5159adb0156839644c03
{
    const unsigned rt_args[] = {unsigned(first), unsigned(rows), unsigned(width), unsigned(capacity), unsigned(inputs), unsigned(outputs)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t rt1, uint64_t rt2, uint64_t rt3, uint64_t rt4, uint64_t rt5) -> uint64_t {
        switch (rt_op) {
        case 0: allocate_output(); return 0;
        case 1: reuse_output(); return 0;
        case 2: pack_tile(unsigned(rt0), rt1); return 0;
        case 3: transpose_grid(unsigned(rt0), unsigned(rt1), unsigned(rt2), unsigned(rt3), unsigned(rt4), unsigned(rt5)); return 0;
        case 4: submit_tile(unsigned(rt0)); return 0;
        case 5: read_tile(unsigned(rt0), rt1); return 0;
        case 6: transpose_grid(unsigned(rt0), unsigned(rt1), unsigned(rt2), unsigned(rt3), unsigned(rt4), unsigned(rt5)); return 0;
        case 7: finish_tile(unsigned(rt0)); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_ane_transfers, rt_args, rt_call);
}
