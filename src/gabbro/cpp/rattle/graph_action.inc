// Rattle-Metal graph_action.rt SHA-256 c51b6dc17764591f8c15bace14fd1de394253542d24d3298a2ee4e2bfa240eed
{
    rattle::Slots<Action, 9> rt_action;
    const unsigned rt_args[] = {unsigned(decode), unsigned(flash), unsigned(multimodal), unsigned(adapted), unsigned(capacity), unsigned(end)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_action.put(0, eager());
        case 1: return rt_action.put(1, eager());
        case 2: return rt_action.put(2, eager());
        case 3: return rt_action.put(3, eager());
        case 4: return rt_action.put(4, eager());
        case 5: return rt_action.put(5, eager());
        case 6: return layer_ready();
        case 7: return rt_action.put(6, eager());
        case 8: return graph_ready();
        case 9: return graph_capacity();
        case 10: return graph_parts();
        case 11: return graph_sparse();
        case 12: return rt_action.put(7, reuse());
        case 13: return rt_action.put(8, capture(rt0, rt1));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_action.get(rattle::run(rattle::rattle_graph_action, rt_args, rt_call)));
}
