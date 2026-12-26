// Rattle-Metal split_layout.rt SHA-256 14191b9e71f7967ce561c2e3f157175e560fb63a5ef29589819fdeee4893917a
{
    const unsigned rt_args[] = {unsigned(len)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned rt4, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: split_schedule(rt0, rt1, rt2, rt3, rt4); return 0;
        case 1: synchronize(); return 0;
        case 2: merge_schedule(rt0); return 0;
        case 3: synchronize(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_split_layout, rt_args, rt_call);
}
