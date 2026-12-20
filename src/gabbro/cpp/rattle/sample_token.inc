// Rattle-Metal sample_token.rt SHA-256 cd0f5a586890e1479d0adbac228892a63bcad59d45bd92c3f869f862e05341e2
{
    const unsigned rt_args[] = {unsigned(width), unsigned(top_k), unsigned(close), unsigned(constrained), unsigned(deterministic), unsigned(trim)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return report_token(rt0);
        case 1: return constrained_token();
        case 2: return report_token(rt0);
        case 3: return maximum();
        case 4: return report_token(rt0);
        case 5: rank_candidates(rt0); return 0;
        case 6: return below_min(rt0);
        case 7: begin_cutoff(rt0); return 0;
        case 8: return subtract_mass(rt0);
        case 9: return draw(rt0);
        case 10: return report_token(rt0);
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_sample_token, rt_args, rt_call);
}
