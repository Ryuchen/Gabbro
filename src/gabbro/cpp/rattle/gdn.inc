// Rattle-Metal gdn.rt SHA-256 71cb86d419d0e8216a4f899ba6509f3cb19628bd022dd417c6ec7007374b8ae1
{
    rattle::Slots<A, 8> rt_tensor;
    rattle::Slots<std::array<A,4>, 1> rt_projections;
    rattle::Slots<std::vector<A>, 4> rt_list;
    rt_tensor.put(0, x);
    rt_tensor.put(1, previous);
    rt_tensor.put(2, state);
    const unsigned rt_args[] = {0, 1, 2, unsigned(decode), unsigned(prompt), unsigned(verify)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_projections.put(0, project_inputs(rt_tensor.get(rt0)));
        case 1: remember(rt_tensor.get(rt0), rt_projections.get(rt1), rt2); return 0;
        case 2: return rt_list.put(0, recurrent_step(rt_projections.get(rt0), rt_tensor.get(rt1), rt_tensor.get(rt2)));
        case 3: save_conv(rt_list.get(rt0), rt1); return 0;
        case 4: save_state(rt_list.get(rt0)); return 0;
        case 5: return rt_tensor.put(3, output_step(rt_list.get(rt0)));
        case 6: return rt_list.put(1, convolution(rt_projections.get(rt0), rt_tensor.get(rt1)));
        case 7: save_conv(rt_list.get(rt0), rt1); return 0;
        case 8: return rt_list.put(2, prompt_delta(rt_list.get(rt0), rt_tensor.get(rt1)));
        case 9: save_state(rt_list.get(rt0)); return 0;
        case 10: return rt_tensor.put(4, norm_gate(rt_list.get(rt0), rt_projections.get(rt1)));
        case 11: return rt_tensor.put(5, output_prompt(rt_tensor.get(rt0)));
        case 12: return rt_list.put(3, delta_update(rt_list.get(rt0), rt_tensor.get(rt1)));
        case 13: save_state(rt_list.get(rt0)); return 0;
        case 14: return rt_tensor.put(6, norm_gate(rt_list.get(rt0), rt_projections.get(rt1)));
        case 15: return rt_tensor.put(7, output_prompt(rt_tensor.get(rt0)));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_gdn, rt_args, rt_call)));
}
