// Rattle-Metal graph_lower.rt SHA-256 b340ed41b2669ef26afe23c3bac50aaabd8f13bb5a95c25cf60b403168f75040
{
    const unsigned rt_args[] = {unsigned(nodes), unsigned(inputs), unsigned(outputs), unsigned(count)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t rt1, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return min_workspace();
        case 1: return inspect_node(unsigned(rt0));
        case 2: set_workspace(rt0); return 0;
        case 3: bind_input(unsigned(rt0)); return 0;
        case 4: lower_node(unsigned(rt0)); return 0;
        case 5: return result_slot(unsigned(rt0));
        case 6: return external_slot(unsigned(rt0));
        case 7: append_shape(unsigned(rt0)); return 0;
        case 8: bind_result(unsigned(rt0), unsigned(rt1)); return 0;
        case 9: publish_plan(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_graph_lower, rt_args, rt_call);
}
