// Rattle-Metal graph_visit.rt SHA-256 d6d47835f9e72e9363bfb16a3fa95c112959efdd875ae03462a0cac79ab9cc74
{
    const unsigned rt_args[] = {unsigned(roots), unsigned(inputs)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return register_input(rt0);
        case 1: aliased_input(); return 0;
        case 2: return visit_root(rt0);
        case 3: return pending_inputs();
        case 4: return visit_input();
        case 5: return collect_outputs();
        case 6: return register_output(rt0);
        case 7: partial_output(); return 0;
        case 8: publish_node(); return 0;
        case 9: return is_used(rt0);
        case 10: disconnected(rt0); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_graph_visit, rt_args, rt_call);
}
