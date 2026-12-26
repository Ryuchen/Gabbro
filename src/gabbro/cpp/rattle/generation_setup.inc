// Rattle-Metal generation_setup.rt SHA-256 76d885a03aad57d0c4c07f634532a98ba3f6be339effbcee69812b43cce37dbc
{
    const unsigned rt_args[] = {unsigned(requested), unsigned(constrained), unsigned(adaptive), unsigned(cost_aware), unsigned(packed), unsigned(multimodal), unsigned(external), unsigned(accelerated)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return shared_events();
        case 1: set_policy(rt0, rt1, rt2); return 0;
        case 2: use_prefix(rt0); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_generation_setup, rt_args, rt_call);
}
