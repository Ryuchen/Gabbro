// Rattle-Metal completion_depth.rt SHA-256 b762ede0f025f2bd3107a0d86b35963fb93cad038f0d567c68dda5a64f6056cb
{
    const unsigned rt_args[] = {unsigned(left), unsigned(limit), unsigned(round), unsigned(paused), unsigned(off)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: consume_pause(); return 0;
        case 1: start_probe(); return 0;
        case 2: return measured(rt0);
        case 3: return measured(rt0);
        case 4: serial(rt0); return 0;
        case 5: return cheaper(rt0, rt1);
        case 6: save_cost(rt0); return 0;
        case 7: pause_proposals(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_completion_depth, rt_args, rt_call);
}
