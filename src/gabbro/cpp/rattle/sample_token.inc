// Rattle-Metal sample_token.rt SHA-256 c76b230f2fba066830270bba8ec153f5237ef28abc7e8213f1144f653382e8cf
{
    const unsigned rt_args[] = {unsigned(width), unsigned(top_k), unsigned(close), unsigned(constrained), unsigned(deterministic), unsigned(trim)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t rt1, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: adjust_scores(); return 0;
        case 1: return report_token(unsigned(rt0));
        case 2: return constrained_token();
        case 3: return report_token(unsigned(rt0));
        case 4: return maximum();
        case 5: return report_token(unsigned(rt0));
        case 6: rank_candidates(unsigned(rt0)); return 0;
        case 7: return sample_mass(unsigned(rt0), unsigned(rt1));
        case 8: return std::bit_cast<uint64_t>(double(next_word()));
        case 9: return std::bit_cast<uint64_t>(double(next_word()));
        case 10: return std::bit_cast<uint64_t>(double(cumulative(unsigned(rt0))));
        case 11: return candidate(unsigned(rt0));
        case 12: return report_token(unsigned(rt0));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_sample_token, rt_args, rt_call);
}
