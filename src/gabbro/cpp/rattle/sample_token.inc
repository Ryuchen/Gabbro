// Rattle-Metal sample_token.rt SHA-256 e5f3d7ed49a174efe6349ae8a6b61dd4768bc90ec6e3e63ee9fccfb64d9b05ce
{
    const unsigned rt_args[] = {unsigned(width), unsigned(top_k), unsigned(close), unsigned(constrained), unsigned(deterministic), unsigned(trim)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: apply_bias(); return 0;
        case 1: apply_penalties(); return 0;
        case 2: return report_token(rt0);
        case 3: return constrained_token();
        case 4: return report_token(rt0);
        case 5: return maximum();
        case 6: return report_token(rt0);
        case 7: rank_candidates(rt0); return 0;
        case 8: return below_min(rt0);
        case 9: begin_cutoff(rt0); return 0;
        case 10: return subtract_mass(rt0);
        case 11: normalize(rt0); return 0;
        case 12: draw_uniform(); return 0;
        case 13: return before_cut(rt0);
        case 14: return candidate(rt0);
        case 15: return report_token(rt0);
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_sample_token, rt_args, rt_call);
}
