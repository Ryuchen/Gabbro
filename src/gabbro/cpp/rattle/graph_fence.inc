// Rattle-Metal graph_fence.rt SHA-256 17a17398fa18355129702d6cfb26021768e754188576ffd4beb9088883f06076
{
    const unsigned rt_args[] = {unsigned(independent), unsigned(base), unsigned(outputs), unsigned(inputs), unsigned(workspace)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return input_slot(unsigned(rt0));
        case 1: drop_fence(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_graph_fence, rt_args, rt_call);
}
