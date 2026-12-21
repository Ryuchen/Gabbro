// Rattle-Metal draft_extend.rt SHA-256 5ab8b5353a2e49c81acb9a38ad5ddc3a1ebf36807fa1b956fbed4000691a52a0
{
    const unsigned rt_args[] = {unsigned(depth)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return std::bit_cast<uint64_t>(double(prefix()));
        case 1: return std::bit_cast<uint64_t>(double(hits(unsigned(rt0))));
        case 2: return std::bit_cast<uint64_t>(double(trials(unsigned(rt0))));
        case 3: return std::bit_cast<uint64_t>(double(cost_at(unsigned(rt0))));
        case 4: return std::bit_cast<uint64_t>(double(cost_at(unsigned(rt0))));
        case 5: return std::bit_cast<uint64_t>(double(cost_at(unsigned(rt0))));
        case 6: return std::bit_cast<uint64_t>(double(expected()));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_draft_extend, rt_args, rt_call);
}
