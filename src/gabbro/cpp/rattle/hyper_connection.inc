// Rattle-Metal hyper_connection.rt SHA-256 edf9daecdb33553fa135de3efa66ac4a3a3789c32f0f10903aba40ba01036b6c
{
    rattle::Slots<A, 6> rt_tensor;
    rattle::Slots<std::pair<A,A>, 5> rt_pair;
    rt_tensor.put(0, h);
    const unsigned rt_args[] = {0, unsigned(n), unsigned(inject), unsigned(planned)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_pair.put(0, short_mix(rt_tensor.get(rt0), rt1));
        case 1: return rt_tensor.put(1, normalize_streams(rt_tensor.get(rt0)));
        case 2: return rt_tensor.put(2, down_active(rt_tensor.get(rt0)));
        case 3: return rt_tensor.put(3, up_projection(rt_tensor.get(rt0)));
        case 4: return rt_pair.put(1, final_mix(rt_tensor.get(rt0), rt_tensor.get(rt1)));
        case 5: return can_pack();
        case 6: return rt_pair.put(2, project_pair(rt_tensor.get(rt0)));
        case 7: return rt_pair.put(3, project_separate(rt_tensor.get(rt0)));
        case 8: return rt_tensor.put(4, low_projection(rt_pair.get(rt0)));
        case 9: return rt_tensor.put(5, up_projection(rt_tensor.get(rt0)));
        case 10: return rt_pair.put(4, blend(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_pair.get(rt2)));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_pair.get(rattle::run(rattle::rattle_hyper_connection, rt_args, rt_call)));
}
