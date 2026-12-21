// Rattle-Metal qsa_write.rt SHA-256 c6a4df4ef3c74b077249d32feee6c48995969488de823e03596df1ebe13da124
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
