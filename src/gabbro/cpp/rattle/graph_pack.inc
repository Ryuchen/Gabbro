// Rattle-Metal graph_pack.rt SHA-256 8feb5220dc78cf91875ebfd6da2f45d901c4822e9a89c442efc98ef53f886c6c
{
    const unsigned rt_args[] = {unsigned(count), unsigned(histories)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: append_slot(rt0); return 0;
        case 1: append_windows(); return 0;
        case 2: append_history(rt0); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_graph_pack, rt_args, rt_call);
}
