// Rattle-Metal completion_observe.rt SHA-256 8cf80280b78b7376abf195601302f314e041c7de350abd6590eaf33c2b752340
{
    const unsigned rt_args[] = {unsigned(depth), unsigned(accepted), unsigned(round), unsigned(probing), unsigned(backoff)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return observe_rates(rt0);
        case 1: record_serial(); return 0;
        case 2: defer_probe(rt0, rt1); return 0;
        case 3: reset_estimates(); return 0;
        case 4: resume_proposals(); return 0;
        case 5: return observe_rates(rt0);
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_completion_observe, rt_args, rt_call);
}
