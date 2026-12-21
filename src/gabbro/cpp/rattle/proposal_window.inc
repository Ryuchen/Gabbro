// Rattle-Metal proposal_window.rt SHA-256 e9289cf77a6c47c9fb98de7386f3659dfa0aa0f69cc944ef2f9d279b89912a08
{
    const unsigned rt_args[] = {unsigned(depth), unsigned(requested), unsigned(available), unsigned(cost), unsigned(external), unsigned(paused), unsigned(vision), unsigned(pending)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: stop_flash(); return 0;
        case 1: propose_flash(rt0); return 0;
        case 2: return lookup_prompt(rt0);
        case 3: defer_draft(); return 0;
        case 4: merge_draft(); return 0;
        case 5: return draft_start();
        case 6: return pending_rows();
        case 7: return accepted_end();
        case 8: invalid_alignment(); return 0;
        case 9: run_mtp(rt0, rt1, rt2, rt3); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_proposal_window, rt_args, rt_call);
}
