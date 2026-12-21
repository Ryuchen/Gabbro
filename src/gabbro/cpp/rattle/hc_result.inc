// Rattle-Metal hc_result.rt SHA-256 49917079af558f7da5a33906e1ead43721cb95f15f44689dcbf7884842addd54
{
    rattle::Slots<std::pair<A,A>, 2> rt_pair;
    const unsigned rt_args[] = {unsigned(inject), unsigned(n)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: select_plan(rt0); return 0;
        case 1: return rt_pair.put(0, mixed(rt0));
        case 2: bind_injection(); return 0;
        case 3: return rt_pair.put(1, injected(rt0, rt1, rt2, rt3));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_pair.get(rattle::run(rattle::rattle_hc_result, rt_args, rt_call)));
}
