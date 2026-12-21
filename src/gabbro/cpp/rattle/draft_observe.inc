// Rattle-Metal draft_observe.rt SHA-256 72dd17d1fa4a0daf17b0eb87331ac7b8af5871ccffa6e1b54efd433641e3c660
{
    const unsigned rt_args[] = {unsigned(depth), unsigned(accepted), unsigned(adaptive), unsigned(update)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t rt1, uint64_t rt2, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return std::bit_cast<uint64_t>(double(elapsed_time()));
        case 1: return std::bit_cast<uint64_t>(double(cost_at(unsigned(rt0))));
        case 2: set_cost(unsigned(rt0), std::bit_cast<double>(rt1)); return 0;
        case 3: set_cost(unsigned(rt0), std::bit_cast<double>(rt1)); return 0;
        case 4: set_cost(unsigned(rt0), std::bit_cast<double>(rt1)); return 0;
        case 5: set_cost(unsigned(rt0), std::bit_cast<double>(rt1)); return 0;
        case 6: return std::bit_cast<uint64_t>(double(hits(unsigned(rt0))));
        case 7: return std::bit_cast<uint64_t>(double(trials(unsigned(rt0))));
        case 8: set_rate(unsigned(rt0), std::bit_cast<double>(rt1), std::bit_cast<double>(rt2)); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_draft_observe, rt_args, rt_call);
}
