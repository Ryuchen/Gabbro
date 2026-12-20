// Rattle-Metal graph_slots.rt SHA-256 3ea3c8bfdc70fa7e66cc21f6a0e373dbffb947dd4dd442064ece5a0c3282cbce
{
    const unsigned rt_args[] = {unsigned(depth)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: bind_ple(); return 0;
        case 1: return is_attention(rt0);
        case 2: bind_kv(rt0); return 0;
        case 3: bind_recurrent(rt0); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_graph_slots, rt_args, rt_call);
}
