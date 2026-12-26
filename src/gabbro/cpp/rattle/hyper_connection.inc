// Rattle-Metal hyper_connection.rt SHA-256 5d6c3c51433340da7578d3527ce6c2af96391c265dd14d3cf21c9776d43b6a3d
{
    rattle::Slots<A, 13> rt_tensor;
    rattle::Slots<std::pair<A,A>, 6> rt_pair;
    rattle::Slots<std::vector<A>, 1> rt_list;
    rt_tensor.put(0, h);
    const unsigned rt_args[] = {0, unsigned(n), unsigned(inject), unsigned(adapted), unsigned(target), unsigned(decode)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_pair.put(0, short_mix(rt_tensor.get(rt0), rt1));
        case 1: return rt_tensor.put(1, dense_input(rt_tensor.get(rt0)));
        case 2: return rt_pair.put(1, short_mix(rt_tensor.get(rt0), rt1));
        case 3: return rt_tensor.put(2, normalize_streams(rt_tensor.get(rt0), rt1));
        case 4: return rt_tensor.put(3, down_active(rt_tensor.get(rt0)));
        case 5: return rt_tensor.put(4, up_projection(rt_tensor.get(rt0)));
        case 6: return rt_pair.put(2, final_mix(rt_tensor.get(rt0), rt_tensor.get(rt1)));
        case 7: return has_packed();
        case 8: return down_adapter();
        case 9: return gate_adapter();
        case 10: return rt_list.put(0, project_pair(rt_tensor.get(rt0), rt1));
        case 11: return rt_tensor.put(5, select_projection(rt_list.get(rt0), rt1));
        case 12: return rt_tensor.put(6, activate_projection(rt_tensor.get(rt0)));
        case 13: return rt_tensor.put(7, select_projection(rt_list.get(rt0), rt1));
        case 14: return rt_tensor.put(8, dense_input(rt_tensor.get(rt0)));
        case 15: return rt_pair.put(3, make_pair(rt_tensor.get(rt0), rt_tensor.get(rt1)));
        case 16: return rt_tensor.put(9, down_active(rt_tensor.get(rt0)));
        case 17: return rt_tensor.put(10, gate_projection(rt_tensor.get(rt0)));
        case 18: return rt_pair.put(4, make_pair(rt_tensor.get(rt0), rt_tensor.get(rt1)));
        case 19: return rt_tensor.put(11, low_projection(rt_pair.get(rt0)));
        case 20: return rt_tensor.put(12, up_projection(rt_tensor.get(rt0)));
        case 21: return rt_pair.put(5, blend(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_pair.get(rt2)));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_pair.get(rattle::run(rattle::rattle_hyper_connection, rt_args, rt_call)));
}
