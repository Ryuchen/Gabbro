// Rattle-Metal ane_shared.rt SHA-256 f559af84bad167fb7b3591904a79c7015b3d858b0ae51f4b5a2555c4e12d733c
{
    const unsigned rt_args[] = {unsigned(ready)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return valid_format(rt0, rt1, rt2);
        case 1: invalid_format(); return 0;
        case 2: prepare_weights(rt0, rt1); return 0;
        case 3: compute_limit(); return 0;
        case 4: compile_shared(rt0); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_ane_shared, rt_args, rt_call);
}
