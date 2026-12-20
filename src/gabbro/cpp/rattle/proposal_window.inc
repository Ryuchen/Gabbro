// Rattle-Metal proposal_window.rt SHA-256 dee0dae1a3f32d3c859266255e1733fd9a7f1425df5d81b7d8fdc9ed42895eaf
{
    const unsigned rt_args[] = {unsigned(depth), unsigned(requested), unsigned(available), unsigned(cost), unsigned(external), unsigned(paused), unsigned(vision), unsigned(pending)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: stop_flash(); return 0;
        case 1: propose_flash(rt0); return 0;
        case 2: return lookup_prompt(rt0);
        case 3: defer_draft(); return 0;
        case 4: merge_draft(); return 0;
        case 5: run_mtp(rt0, rt1); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_proposal_window, rt_args, rt_call);
}
