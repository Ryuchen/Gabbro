// Rattle-Metal decode_round.rt SHA-256 2b0b5322c65eaed82321c3c76c8442b4062e896569b58022f30f50f0ef82962f
{
    const unsigned rt_args[] = {unsigned(left), unsigned(depth), unsigned(cost), unsigned(adaptive), unsigned(adapted), unsigned(greedy)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return cost_depth(rt0);
        case 1: return adaptive_depth();
        case 2: return available_depth(rt0);
        case 3: return propose_tokens(rt0, rt1);
        case 4: return block_rows();
        case 5: target_rows(rt0, rt1); return 0;
        case 6: adapter_ids(); return 0;
        case 7: adapter_scores(); return 0;
        case 8: head_ids(); return 0;
        case 9: head_scores(); return 0;
        case 10: return confirm_window();
        case 11: return settle_rows(rt0);
        case 12: return matches_boundary(rt0);
        case 13: commit_external(rt0); return 0;
        case 14: retain_segment(); return 0;
        case 15: record_lookup(rt0, rt1); return 0;
        case 16: observe_rows(rt0); return 0;
        case 17: return external_active();
        case 18: record_depth(rt0, rt1); return 0;
        case 19: record_acceptance(rt0, rt1); return 0;
        case 20: return external_active();
        case 21: commit_external(rt0); return 0;
        case 22: finish_round(rt0, rt1, rt2); return 0;
        case 23: return deliver_row(rt0);
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_decode_round, rt_args, rt_call);
}
