// Rattle-Metal expert_bind.rt SHA-256 b079ae784146f9b85cc03aa11570e715ef10fb4b964d40da8af69b1363d320a0
{
    const unsigned rt_args[] = {unsigned(shared_down), unsigned(shared_gate), unsigned(shared_up), unsigned(shared_scale), unsigned(routed_down), unsigned(routed_pair)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: bind_weight(rt0); return 0;
        case 1: bind_scales(rt0); return 0;
        case 2: bind_biases(rt0); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_expert_bind, rt_args, rt_call);
}
