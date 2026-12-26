// Rattle-Metal attention_dispatch.rt SHA-256 862ca1aa5f3511d9da3cdf162e64a9ee789281135999d06174af28712b60c4f6
{
    const unsigned rt_args[] = {unsigned(rows), unsigned(blocks), unsigned(indexed)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned rt4, unsigned rt5) -> unsigned {
        switch (rt_op) {
        case 0: bind_scan(rt0, rt1); return 0;
        case 1: scan_grid(rt0, rt1, rt2, rt3, rt4, rt5); return 0;
        case 2: scan_grid(rt0, rt1, rt2, rt3, rt4, rt5); return 0;
        case 3: scan_grid(rt0, rt1, rt2, rt3, rt4, rt5); return 0;
        case 4: synchronize(); return 0;
        case 5: bind_finish(); return 0;
        case 6: bind_direct(); return 0;
        case 7: finish_grid(rt0, rt1, rt2); return 0;
        case 8: synchronize(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_attention_dispatch, rt_args, rt_call);
}
