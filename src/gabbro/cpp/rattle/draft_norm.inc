// Rattle-Metal draft_norm.rt SHA-256 a0f3c88839919fd07fed250a04d7b2e0531b1749ae33cd5b460e9b5c00b0c90b
{
    const unsigned rt_args[] = {unsigned(width), unsigned(previous_count)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: select_current(); return 0;
        case 1: select_previous(rt0); return 0;
        case 2: return is_half();
        case 3: return append_half(rt0, rt1);
        case 4: return append_float(rt0, rt1);
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_draft_norm, rt_args, rt_call);
}
