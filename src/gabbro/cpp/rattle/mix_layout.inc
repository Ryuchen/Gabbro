// Rattle-Metal mix_layout.rt SHA-256 1e6e841299b4e0ea4c97e49f769a51af4cd0d5e8434b16127f3cf904ca6d6f7a
{
    rattle::Slots<MixLayout, 1> rt_mix;
    const unsigned rt_args[] = {unsigned(rows), unsigned(inject)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned rt4, unsigned rt5) -> unsigned {
        switch (rt_op) {
        case 0: return rt_mix.put(0, mix_schedule(rt0, rt1, rt2, rt3, rt4, rt5));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_mix.get(rattle::run(rattle::rattle_mix_layout, rt_args, rt_call)));
}
