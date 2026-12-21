// Rattle-Metal graph_execute.rt SHA-256 382b914ae5d2b4c168a291f0009575a3246a06fcf0881d7c97b645f47cf0bc28
{
    const unsigned rt_args[] = {unsigned(roots)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return visit_root(rt0);
        case 1: return pending_inputs();
        case 2: return visit_input();
        case 3: publish_node(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_graph_execute, rt_args, rt_call);
}
