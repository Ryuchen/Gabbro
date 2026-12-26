// Rattle-Metal decode_round.rt SHA-256 fcdf8620dc4e91f03dc2b4c358bafa6d826b9aaf423592cc035130855a30ddaa
{
    const unsigned rt_args[] = {unsigned(left), unsigned(depth), unsigned(cost), unsigned(adaptive), unsigned(adapted), unsigned(greedy)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return cost_depth(rt0);
        case 1: return adaptive_depth();
        case 2: return available_depth(rt0);
        case 3: return propose_tokens(rt0, rt1);
        case 4: return block_rows();
        case 5: return joint_window();
        case 6: target_rows(rt0, rt1); return 0;
        case 7: adapter_ids(); return 0;
        case 8: adapter_scores(); return 0;
        case 9: head_ids(); return 0;
        case 10: head_scores(); return 0;
        case 11: return confirm_window();
        case 12: return settle_rows(rt0);
        case 13: return matches_boundary(rt0);
        case 14: commit_external(rt0); return 0;
        case 15: retain_segment(); return 0;
        case 16: record_lookup(rt0, rt1); return 0;
        case 17: observe_rows(rt0); return 0;
        case 18: return external_active();
        case 19: record_depth(rt0, rt1); return 0;
        case 20: record_acceptance(rt0, rt1); return 0;
        case 21: return external_active();
        case 22: commit_external(rt0); return 0;
        case 23: finish_round(rt0, rt1, rt2); return 0;
        case 24: return deliver_row(rt0);
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_decode_round, rt_args, rt_call);
}
