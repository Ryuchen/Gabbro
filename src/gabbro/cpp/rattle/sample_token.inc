// Rattle-Metal sample_token.rt SHA-256 06c3fe24e0f0b9b5d5bbb8165ee493a10348a46443d3a3028f4c58d590b17e1d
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
        case 11: return draw(rt0);
        case 12: return report_token(rt0);
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_sample_token, rt_args, rt_call);
}
