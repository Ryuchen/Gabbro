// Rattle-Metal graph_slots.rt SHA-256 5204107750bed7a914a72b6edc7bdc33e1e5601ff3e87858be86ce0a6ccbd4c7
{
    const unsigned rt_args[] = {unsigned(depth)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: reserve_inputs(rt0, rt1); return 0;
        case 1: bind_tokens(); return 0;
        case 2: bind_position(); return 0;
        case 3: bind_embedding(); return 0;
        case 4: bind_ple(); return 0;
        case 5: return is_attention(rt0);
        case 6: bind_keys(rt0); return 0;
        case 7: bind_values(rt0); return 0;
        case 8: bind_index(rt0); return 0;
        case 9: bind_conv(rt0); return 0;
        case 10: bind_recurrent_state(rt0); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_graph_slots, rt_args, rt_call);
}
