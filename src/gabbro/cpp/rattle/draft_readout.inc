// Rattle-Metal draft_readout.rt SHA-256 1600d8116624a55ccc6dfaa54014ee7677ea808a1bedcab6d9d393e7fe675b8a
{
    rattle::Slots<std::vector<A>, 1> rt_list;
    const unsigned rt_args[] = {unsigned(cached)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: project_logits(); return 0;
        case 1: select_top(); return 0;
        case 2: publish(); return 0;
        case 3: bind_hidden(); return 0;
        case 4: bind_head(); return 0;
        case 5: bind_selection(); return 0;
        case 6: return rt_list.put(0, evaluate(rt0));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_list.get(rattle::run(rattle::rattle_draft_readout, rt_args, rt_call)));
}
