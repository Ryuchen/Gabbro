// Rattle-Metal adaptive_depth.rt SHA-256 970a4cbbf5a38dff133053eb24528059fb6f7cd298316f5ceb258b2e367341a4
{
    const unsigned rt_args[] = {unsigned(maximum), unsigned(rounds)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return std::bit_cast<uint64_t>(double(cost_at(unsigned(rt0))));
        case 1: return std::bit_cast<uint64_t>(double(cost_at(unsigned(rt0))));
        case 2: return std::bit_cast<uint64_t>(double(hits(unsigned(rt0))));
        case 3: return std::bit_cast<uint64_t>(double(trials(unsigned(rt0))));
        case 4: return std::bit_cast<uint64_t>(double(cost_at(unsigned(rt0))));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_adaptive_depth, rt_args, rt_call);
}
