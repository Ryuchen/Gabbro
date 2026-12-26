// Rattle-Metal graph_unpack.rt SHA-256 52cd846306fc654a1fb30aa027f9ce068e9b23b53e0aa79ed6157588c2370e97
{
    const unsigned rt_args[] = {unsigned(slots), unsigned(verifying), unsigned(windows), unsigned(width), unsigned(outputs)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: publish_slot(rt0, rt1); return 0;
        case 1: publish_windows(rt0, rt1); return 0;
        case 2: publish_history(rt0, rt1); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_graph_unpack, rt_args, rt_call);
}
