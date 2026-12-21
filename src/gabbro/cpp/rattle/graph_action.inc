// Rattle-Metal graph_action.rt SHA-256 ee4033fb491fad50289695e7edde2e8d2381453d8c8399c1753ea1e8ce9ffefe
{
    rattle::Slots<Action, 10> rt_action;
    const unsigned rt_args[] = {unsigned(decode), unsigned(flash), unsigned(multimodal), unsigned(adapted), unsigned(n), unsigned(end)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_action.put(0, eager());
        case 1: return rt_action.put(1, eager());
        case 2: return rt_action.put(2, eager());
        case 3: return rt_action.put(3, eager());
        case 4: return has_keys(rt0);
        case 5: return rt_action.put(4, eager());
        case 6: return cache_extent(rt0, rt1);
        case 7: return rt_action.put(5, eager());
        case 8: return rt_action.put(6, eager());
        case 9: return layer_ready(rt0, rt1);
        case 10: return rt_action.put(7, eager());
        case 11: select_plan(rt0); return 0;
        case 12: return graph_ready();
        case 13: return graph_capacity();
        case 14: return graph_parts();
        case 15: return graph_sparse();
        case 16: return rt_action.put(8, reuse());
        case 17: return rt_action.put(9, capture(rt0, rt1, rt2));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_action.get(rattle::run(rattle::rattle_graph_action, rt_args, rt_call)));
}
