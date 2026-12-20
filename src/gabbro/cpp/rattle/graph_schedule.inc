// Rattle-Metal graph_schedule.rt SHA-256 0e4c091aab2914c2ba88893843db62bd449dc1f07dab71fe4105ba596959ee0b
{
    const unsigned rt_args[] = {unsigned(nodes), unsigned(slots), unsigned(outputs)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return input_count(rt0);
        case 1: return read_slot(rt0, rt1);
        case 2: set_last(rt0, rt1); return 0;
        case 3: mark_result(rt0, rt1); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_graph_schedule, rt_args, rt_call);
}
