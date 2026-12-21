// Rattle-Metal graph_consume.rt SHA-256 8a1546177bc19d550ef8adbef8c10e8115cb0e25f86438c2e91b15540c8cecdf
{
    const unsigned rt_args[] = {unsigned(nodes), unsigned(slots)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t rt1, uint64_t rt2, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return input_count(unsigned(rt0));
        case 1: reserve_flags(unsigned(rt0), unsigned(rt1)); return 0;
        case 2: return read_slot(unsigned(rt0), unsigned(rt1));
        case 3: return last_read(unsigned(rt0));
        case 4: consume(unsigned(rt0), unsigned(rt1), unsigned(rt2)); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_graph_consume, rt_args, rt_call);
}
