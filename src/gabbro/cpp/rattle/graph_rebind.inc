// Rattle-Metal graph_rebind.rt SHA-256 5a652aff2dda02b63dd4b2267183133de38755d09b4ecd789942ea8ab2b6a6ff
{
    const unsigned rt_args[] = {unsigned(steps), unsigned(base), unsigned(scratch), unsigned(count), unsigned(args)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t rt1, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return append_step(unsigned(rt0));
        case 1: return binding_source(unsigned(rt0));
        case 2: return binding_index(unsigned(rt0));
        case 3: return resolve_input(unsigned(rt0));
        case 4: bind_slot(unsigned(rt0), unsigned(rt1)); return 0;
        case 5: bind_constant(unsigned(rt0), unsigned(rt1)); return 0;
        case 6: bind_slot(unsigned(rt0), unsigned(rt1)); return 0;
        case 7: bind_scratch(unsigned(rt0), unsigned(rt1)); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_graph_rebind, rt_args, rt_call);
}
