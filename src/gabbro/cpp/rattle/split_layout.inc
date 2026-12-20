// Rattle-Metal split_layout.rt SHA-256 084e9567aeda4bae43fdc8e3f7fdf5d33b1db65c680d7161b69aa301c3c5281d
{
    rattle::Slots<SplitLayout, 1> rt_split;
    const unsigned rt_args[] = {unsigned(len)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_split.put(0, split_schedule(rt0, rt1, rt2));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_split.get(rattle::run(rattle::rattle_split_layout, rt_args, rt_call)));
}
