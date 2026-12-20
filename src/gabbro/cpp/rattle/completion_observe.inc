// Rattle-Metal completion_observe.rt SHA-256 38ccf791726c9e54cc140e71f0a709d898aee85c88842e5bfc06191ba760eb63
{
    const unsigned rt_args[] = {unsigned(depth), unsigned(accepted), unsigned(round), unsigned(probing), unsigned(backoff)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return update_cost(rt0);
        case 1: record_serial(); return 0;
        case 2: defer_probe(rt0); return 0;
        case 3: reset_estimates(); return 0;
        case 4: resume_proposals(); return 0;
        case 5: update_rate(rt0, rt1); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_completion_observe, rt_args, rt_call);
}
