// Rattle-Metal draft_mix.rt SHA-256 9254384bf3eac861d20f15e98ef3d5bbc0723586ad038d7dea323e7889282e66
{
    rattle::Slots<std::vector<A>, 1> rt_list;
    rattle::Slots<A, 5> rt_tensor;
    rattle::Slots<std::pair<A,A>, 3> rt_pair;
    const unsigned rt_args[] = {unsigned(inject), unsigned(packed)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_list.put(0, packed_pair(rt0, rt1, rt2, rt3));
        case 1: return rt_tensor.put(0, component(rt_list.get(rt0), rt1));
        case 2: return rt_tensor.put(1, up_projection(rt_tensor.get(rt0)));
        case 3: return rt_tensor.put(2, component(rt_list.get(rt0), rt1));
        case 4: return rt_pair.put(0, combine_pair(rt_tensor.get(rt0), rt_tensor.get(rt1)));
        case 5: return rt_tensor.put(3, down_active());
        case 6: return rt_tensor.put(4, up_projection(rt_tensor.get(rt0)));
        case 7: return rt_pair.put(1, finish_mix(rt_tensor.get(rt0)));
        case 8: return rt_pair.put(2, inject_mix(rt_tensor.get(rt0)));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_pair.get(rattle::run(rattle::rattle_draft_mix, rt_args, rt_call)));
}
