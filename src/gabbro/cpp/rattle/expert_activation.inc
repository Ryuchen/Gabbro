// Rattle-Metal expert_activation.rt SHA-256 259ca5677a1777b71c73a5491f24535e3295206a536578fe2bd60c331035a0c6
{
    const unsigned rt_args[] = {unsigned(separate_input), unsigned(columns)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return element_count();
        case 1: bind_up(); return 0;
        case 2: separate_kernel(unsigned(rt0)); return 0;
        case 3: packed_kernel(unsigned(rt0)); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_expert_activation, rt_args, rt_call);
}
