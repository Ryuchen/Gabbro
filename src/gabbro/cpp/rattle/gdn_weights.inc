// Rattle-Metal gdn_weights.rt SHA-256 ea0832cf1f5875e041cb59453f41d330ad1e3a4d2e73ebc22c4e3d900d25e4af
{
    const unsigned rt_args[] = {unsigned(gdn8), unsigned(qkv), unsigned(z), unsigned(gates)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: check_fixed(rt0, rt1, rt2, rt3); return 0;
        case 1: check_affine(rt0, rt1); return 0;
        case 2: check_output(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_gdn_weights, rt_args, rt_call);
}
