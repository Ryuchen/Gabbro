// Rattle-Metal graph_allocate.rt SHA-256 c561b282b00834b540aea4c9776520d3d0533d1794a3033cae9e5470c100c8c3
{
    const unsigned rt_args[] = {unsigned(node), unsigned(base), unsigned(width), unsigned(completed), unsigned(outputs)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return external_index(rt0);
        case 1: bind_output(rt0); return 0;
        case 2: return find_block(rt0, rt1);
        case 3: return block_count();
        case 4: reserve_block(rt0); return 0;
        case 5: return last_read(rt0);
        case 6: bind_block(rt0, rt1); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_graph_allocate, rt_args, rt_call);
}
