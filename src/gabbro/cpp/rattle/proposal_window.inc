// Rattle-Metal proposal_window.rt SHA-256 dec2d4b31c4cbe7790940be0e021be52c47967d5b54c37dc599754960c6e4ac8
{
    const unsigned rt_args[] = {unsigned(depth), unsigned(requested), unsigned(available), unsigned(cost), unsigned(external), unsigned(paused), unsigned(vision), unsigned(pending)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: stop_flash(); return 0;
        case 1: propose_flash(rt0); return 0;
        case 2: defer_draft(); return 0;
        case 3: return lookup_prompt(rt0);
        case 4: merge_draft(); return 0;
        case 5: run_mtp(rt0, rt1); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_proposal_window, rt_args, rt_call);
}
