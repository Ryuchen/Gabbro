// Rattle-Metal decode_round.rt SHA-256 91a8b39552c53b322bfe01994bc89d55bb6dbc909a6b7f6f6b2b45d512cd61bd
{
    const unsigned rt_args[] = {unsigned(left), unsigned(depth), unsigned(cost), unsigned(adaptive), unsigned(adapted), unsigned(greedy)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return cost_depth(rt0);
        case 1: return adaptive_depth();
        case 2: return available_depth(rt0);
        case 3: return propose_tokens(rt0, rt1);
        case 4: return target_rows();
        case 5: project_adapter(rt0); return 0;
        case 6: project_head(rt0); return 0;
        case 7: return confirm_window();
        case 8: return settle_rows(rt0);
        case 9: record_lookup(rt0, rt1); return 0;
        case 10: observe_rows(rt0); return 0;
        case 11: record_acceptance(rt0, rt1); return 0;
        case 12: return external_active();
        case 13: commit_external(rt0); return 0;
        case 14: finish_round(rt0, rt1, rt2); return 0;
        case 15: return deliver_row(rt0);
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_decode_round, rt_args, rt_call);
}
