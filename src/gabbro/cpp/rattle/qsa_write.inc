// Rattle-Metal qsa_write.rt SHA-256 f7c1b42b4c82c812a687eaddc69c42c4004af0ebbd229564168b9af2102bf9b3
{
    const unsigned rt_args[] = {unsigned(total), unsigned(inputs), unsigned(reuse)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: reuse_storage(); return 0;
        case 1: allocate_storage(); return 0;
        case 2: encode(rt0, rt1, rt2, rt3); return 0;
        case 3: encode(rt0, rt1, rt2, rt3); return 0;
        case 4: dispatch(rt0, rt1, rt2); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_qsa_write, rt_args, rt_call);
}
