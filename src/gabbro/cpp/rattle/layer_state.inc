// Rattle-Metal layer_state.rt SHA-256 9a19120fe846f528c8f398f6ac2142c03ce99b9bff7cfa2969309e1a90a8ff46
{
    const unsigned rt_args[] = {unsigned(rows), unsigned(verifying), unsigned(restoring)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: restored_slots(rt0, rt1); return 0;
        case 1: state_window(rt0, rt1, rt2, rt3); return 0;
        case 2: state_window(rt0, rt1, rt2, rt3); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_layer_state, rt_args, rt_call);
}
