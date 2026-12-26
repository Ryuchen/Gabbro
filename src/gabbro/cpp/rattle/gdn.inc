// Rattle-Metal gdn.rt SHA-256 85e23e037ca5bfe2f6cf8c50d4ad81c88d89f3e08c7ad25868ed4569ae42af6f
{
    rattle::Slots<A, 16> rt_tensor;
    rattle::Slots<std::array<A,4>, 1> rt_projections;
    rattle::Slots<std::vector<A>, 5> rt_list;
    rt_tensor.put(0, x);
    const unsigned rt_args[] = {0, unsigned(has_conv), unsigned(has_state), unsigned(decode), unsigned(prompt), unsigned(verify), unsigned(width)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned rt4, unsigned rt5) -> unsigned {
        switch (rt_op) {
        case 0: return rt_tensor.put(1, cached_conv());
        case 1: return rt_tensor.put(2, empty_conv(rt0, rt1));
        case 2: return rt_tensor.put(3, cached_state());
        case 3: return rt_tensor.put(4, empty_state(rt0, rt1, rt2));
        case 4: return rt_projections.put(0, project_inputs(rt_tensor.get(rt0)));
        case 5: return rt_tensor.put(5, projected_input(rt_projections.get(rt0), rt1));
        case 6: return rt_tensor.put(6, projected_input(rt_projections.get(rt0), rt1));
        case 7: return rt_tensor.put(7, projected_input(rt_projections.get(rt0), rt1));
        case 8: return rt_tensor.put(8, projected_input(rt_projections.get(rt0), rt1));
        case 9: checkpoint_inputs(rt_tensor.get(rt0), rt_tensor.get(rt1)); return 0;
        case 10: return rt_list.put(0, recurrent_step(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_tensor.get(rt2), rt_tensor.get(rt3), rt_tensor.get(rt4), rt_tensor.get(rt5)));
        case 11: remember_delta(rt_tensor.get(rt0), rt_list.get(rt1), rt2, rt3, rt4); return 0;
        case 12: save_conv(rt_list.get(rt0), rt1); return 0;
        case 13: save_state(rt_list.get(rt0), rt1); return 0;
        case 14: return planned_output();
        case 15: return rt_tensor.put(9, output_step(rt_list.get(rt0), rt1));
        case 16: return rt_tensor.put(10, step_value(rt_list.get(rt0), rt1));
        case 17: return rt_tensor.put(11, output_prompt(rt_tensor.get(rt0)));
        case 18: append_window(rt_tensor.get(rt0), rt_tensor.get(rt1)); return 0;
        case 19: return rt_list.put(1, convolution(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_tensor.get(rt2), rt_tensor.get(rt3)));
        case 20: save_conv(rt_list.get(rt0), rt1); return 0;
        case 21: return rt_list.put(2, select_parts(rt_list.get(rt0), rt1, rt2, rt3, rt4, rt5));
        case 22: return rt_list.put(3, prompt_delta(rt_list.get(rt0), rt_tensor.get(rt1)));
        case 23: save_state(rt_list.get(rt0), rt1); return 0;
        case 24: return rt_tensor.put(12, norm_gate(rt_list.get(rt0), rt_tensor.get(rt1), rt2));
        case 25: return rt_tensor.put(13, output_prompt(rt_tensor.get(rt0)));
        case 26: return rt_list.put(4, delta_update(rt_list.get(rt0), rt_tensor.get(rt1), rt2));
        case 27: save_state(rt_list.get(rt0), rt1); return 0;
        case 28: return rt_tensor.put(14, norm_gate(rt_list.get(rt0), rt_tensor.get(rt1), rt2));
        case 29: return rt_tensor.put(15, output_prompt(rt_tensor.get(rt0)));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_gdn, rt_args, rt_call)));
}
