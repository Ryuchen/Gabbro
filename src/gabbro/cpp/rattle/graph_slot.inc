// Rattle-Metal graph_slot.rt SHA-256 0dc6b5629ff66ff95b039925938070283c1ef0b82bc4eed94f10eaae510c9fe2
{
    const unsigned rt_args[] = {unsigned(count), unsigned(completed)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return required_bytes();
        case 1: return last_use(unsigned(rt0));
        case 2: return block_bytes(unsigned(rt0));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_graph_slot, rt_args, rt_call);
}
