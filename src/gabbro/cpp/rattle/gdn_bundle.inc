// Rattle-Metal gdn_bundle.rt SHA-256 1f426b201916dd48ad7e573e574cf1f43e823845284ee49135afae73ad3c82ef
{
    rattle::Slots<std::array<A,4>, 1> rt_projections;
    const unsigned rt_args[] = {unsigned(n)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return valid_input(rt0);
        case 1: invalid_input(); return 0;
        case 2: return select_plan(rt0);
        case 3: prepare(rt0, rt1, rt2, rt3); return 0;
        case 4: return rt_projections.put(0, project(rt0, rt1, rt2, rt3));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_projections.get(rattle::run(rattle::rattle_gdn_bundle, rt_args, rt_call)));
}
