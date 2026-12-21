// Rattle-Metal sample_logz.rt SHA-256 2cfc2d656055bdc2919e91484cc1d56ab4d3595ae28e9d45e73b58893738e94f
{
    const unsigned rt_args[] = {unsigned(size), unsigned(selected), unsigned(count), unsigned(first_special), unsigned(end_id)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t rt1, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: rank_candidates(unsigned(rt0)); return 0;
        case 1: return candidate(unsigned(rt0));
        case 2: return std::bit_cast<uint64_t>(double(score(unsigned(rt0))));
        case 3: return std::bit_cast<uint64_t>(double(score(unsigned(rt0))));
        case 4: return std::bit_cast<uint64_t>(double(exponential(std::bit_cast<double>(rt0))));
        case 5: return std::bit_cast<uint64_t>(double(logarithm(std::bit_cast<double>(rt0))));
        case 6: return candidate(unsigned(rt0));
        case 7: return std::bit_cast<uint64_t>(double(score(unsigned(rt0))));
        case 8: top_entry(unsigned(rt0), std::bit_cast<double>(rt1)); return 0;
        case 9: return std::bit_cast<uint64_t>(double(score(unsigned(rt0))));
        case 10: selected_entry(unsigned(rt0), std::bit_cast<double>(rt1)); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_sample_logz, rt_args, rt_call);
}
