// Rattle-Metal completion_depth.rt SHA-256 20bdb34a805c583b44f4eee1f8010217fc91e292d8fa355eea4033647d0c1a67
{
    const unsigned rt_args[] = {unsigned(left), unsigned(limit), unsigned(round), unsigned(pause), unsigned(off), unsigned(backoff)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t rt1, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: set_pause(unsigned(rt0)); return 0;
        case 1: start_probe(); return 0;
        case 2: return measured(unsigned(rt0));
        case 3: return measured(unsigned(rt0));
        case 4: return std::bit_cast<uint64_t>(double(cost_at(unsigned(rt0))));
        case 5: return std::bit_cast<uint64_t>(double(estimate(unsigned(rt0))));
        case 6: return std::bit_cast<uint64_t>(double(hits(unsigned(rt0))));
        case 7: return std::bit_cast<uint64_t>(double(trials(unsigned(rt0))));
        case 8: return std::bit_cast<uint64_t>(double(estimate(unsigned(rt0))));
        case 9: return std::bit_cast<uint64_t>(double(cost_at(unsigned(rt0))));
        case 10: return std::bit_cast<uint64_t>(double(estimate(unsigned(rt0))));
        case 11: save_cost(unsigned(rt0), std::bit_cast<double>(rt1)); return 0;
        case 12: set_pause(unsigned(rt0)); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_completion_depth, rt_args, rt_call);
}
