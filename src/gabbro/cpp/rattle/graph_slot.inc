// Rattle-Metal graph_slot.rt SHA-256 7c08654cb1f43958a81975c35f6fe8e7dcdb13bf195784021a80efce1c713df4
{
    const unsigned rt_args[] = {unsigned(count), unsigned(completed)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return last_use(rt0);
        case 1: return fits(rt0);
        case 2: return smaller(rt0, rt1);
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_graph_slot, rt_args, rt_call);
}
