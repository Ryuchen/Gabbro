// Rattle-Metal expert_output.rt SHA-256 7fb6ec8878aadb97f9ff21f5b340952b06355c77e09d4d30a4f3eaa8e2d378ed
{
    const unsigned rt_args[] = {unsigned(inject)};
    auto rt_call = [&](unsigned rt_op, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: bind_logits(); return 0;
        case 1: bind_residual(); return 0;
        case 2: bind_scale(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_expert_output, rt_args, rt_call);
}
