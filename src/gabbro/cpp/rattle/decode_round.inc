// Rattle-Metal decode_round.rt SHA-256 e8b4019eba6bff82f202958cfa1f8a05d048a512426ef005ce70a4f7f1cd79c1
{
    const unsigned rt_args[] = {unsigned(left), unsigned(depth), unsigned(cost), unsigned(adaptive), unsigned(adapted), unsigned(greedy)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return cost_depth(rt0);
        case 1: return adaptive_depth();
        case 2: return available_depth(rt0);
        case 3: return propose_tokens(rt0, rt1);
        case 4: return target_rows();
        case 5: adapter_ids(); return 0;
        case 6: adapter_scores(); return 0;
        case 7: head_ids(); return 0;
        case 8: head_scores(); return 0;
        case 9: return confirm_window();
        case 10: return settle_rows(rt0);
        case 11: record_lookup(rt0, rt1); return 0;
        case 12: observe_rows(rt0); return 0;
        case 13: return external_active();
        case 14: record_depth(rt0, rt1); return 0;
        case 15: record_acceptance(rt0, rt1); return 0;
        case 16: return external_active();
        case 17: commit_external(rt0); return 0;
        case 18: finish_round(rt0, rt1, rt2); return 0;
        case 19: return deliver_row(rt0);
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_decode_round, rt_args, rt_call);
}
