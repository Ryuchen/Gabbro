// Rattle-Metal candidate_order.rt SHA-256 2aaba3dc26e5abc36c71562ea82f50a01a7947b17aeeafc82ddba106871a7254
{
    const unsigned rt_args[] = {unsigned(a), unsigned(b), unsigned(constrained)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return std::bit_cast<uint64_t>(double(score(unsigned(rt0))));
        case 1: return std::bit_cast<uint64_t>(double(score(unsigned(rt0))));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_candidate_order, rt_args, rt_call);
}
