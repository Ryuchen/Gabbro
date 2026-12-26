// Rattle-Metal graph_allocate.rt SHA-256 d7cc581d0d926aadb4e3d7144d7cbc1161b7263a09be5ecab9bf763808c62ff6
{
    const unsigned rt_args[] = {unsigned(node), unsigned(base), unsigned(width), unsigned(completed), unsigned(outputs)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t rt1, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return fenced();
        case 1: set_completed(unsigned(rt0)); return 0;
        case 2: return external_index(unsigned(rt0));
        case 3: bind_output(unsigned(rt0)); return 0;
        case 4: return element_bytes(unsigned(rt0));
        case 5: return rank(unsigned(rt0));
        case 6: return dimension(unsigned(rt0), unsigned(rt1));
        case 7: return find_block(rt0, unsigned(rt1));
        case 8: return block_count();
        case 9: reserve_block(rt0); return 0;
        case 10: return last_read(unsigned(rt0));
        case 11: bind_block(unsigned(rt0), unsigned(rt1)); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_graph_allocate, rt_args, rt_call);
}
