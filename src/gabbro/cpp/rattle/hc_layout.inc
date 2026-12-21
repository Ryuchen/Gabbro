// Rattle-Metal hc_layout.rt SHA-256 bba67c73d6c1f7946942a3f2b2b0d62cebd61277505e71190ca7ddee3211320c
{
    const unsigned rt_args[] = {unsigned(inject)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: check_norm(rt0); return 0;
        case 1: projection(rt0, rt1, rt2, rt3); return 0;
        case 2: projection(rt0, rt1, rt2, rt3); return 0;
        case 3: projection(rt0, rt1, rt2, rt3); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_hc_layout, rt_args, rt_call);
}
