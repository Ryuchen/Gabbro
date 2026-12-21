// Rattle-Metal draft_defaults.rt SHA-256 60006f6c686198e0003a6fa7cb9db145b220e416769822453813a80d0d1c6c17
{
    const unsigned rt_args[] = {unsigned(adaptive), unsigned(reset)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t rt1, uint64_t rt2, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: set_cost(unsigned(rt0), std::bit_cast<double>(rt1)); return 0;
        case 1: set_cost(unsigned(rt0), std::bit_cast<double>(rt1)); return 0;
        case 2: set_cost(unsigned(rt0), std::bit_cast<double>(rt1)); return 0;
        case 3: set_cost(unsigned(rt0), std::bit_cast<double>(rt1)); return 0;
        case 4: set_rate(unsigned(rt0), std::bit_cast<double>(rt1), std::bit_cast<double>(rt2)); return 0;
        case 5: set_rate(unsigned(rt0), std::bit_cast<double>(rt1), std::bit_cast<double>(rt2)); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_draft_defaults, rt_args, rt_call);
}
