// Rattle-Metal delta_layout.rt SHA-256 0bb8b7c951b7e72e8ca8dc6dbfc6604d1a1c50c8d3fad3b6cf1d79b119942ddd
{
    const unsigned rt_args[] = {unsigned(n), unsigned(save)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: run_delta(rt0, rt1, rt2); return 0;
        case 1: run_delta(rt0, rt1, rt2); return 0;
        case 2: split_states(rt0, rt1, rt2, rt3); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_delta_layout, rt_args, rt_call);
}
