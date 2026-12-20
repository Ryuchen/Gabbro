// Rattle-Metal graph_visit.rt SHA-256 82de0a1339d5406ff22fac387bed8df18afcfb2b32bff47eed3dfbdcf7b166b6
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
    rattle::run(rattle::rattle_graph_visit, rt_args, rt_call);
}
