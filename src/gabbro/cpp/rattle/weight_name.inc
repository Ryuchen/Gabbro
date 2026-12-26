// Rattle-Metal weight_name.rt SHA-256 32881330d74bf5296ad7cb4841aa0cfe50c41ee7a3403bc49bbf7a7d3f9e2aa3
{
    const unsigned rt_args[] = {unsigned(prefixes)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return starts_with(rt0);
        case 1: return prefix_length(rt0);
        case 2: return draft_at(rt0);
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_weight_name, rt_args, rt_call);
}
