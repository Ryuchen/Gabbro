// Rattle-Metal layer.rt SHA-256 6404290e033aa88cf979b4ff0cf2de507121a259ac1ee97ebbccbf1c6a83e0d9
{
    rattle::Slots<A, 10> rt_tensor;
    rattle::Slots<std::vector<A>, 2> rt_list;
    rattle::Slots<std::pair<A,A>, 3> rt_pair;
    rt_tensor.put(0, h);
    const unsigned rt_args[] = {0, unsigned(linear), unsigned(trace), unsigned(split), unsigned(recorded)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_list.put(0, project_heads(rt_tensor.get(rt0)));
        case 1: bind_attention(rt_list.get(rt0)); return 0;
        case 2: return rt_pair.put(0, mix_attention(rt_tensor.get(rt0)));
        case 3: return rt_tensor.put(1, run_attention(rt_tensor.get(rt0), rt_pair.get(rt1)));
        case 4: bind_hidden(rt_tensor.get(rt0)); return 0;
        case 5: bind_state(); return 0;
        case 6: return rt_list.put(1, replay_body());
        case 7: restore_state(rt_list.get(rt0)); return 0;
        case 8: return rt_tensor.put(2, hidden_output(rt_list.get(rt0)));
        case 9: return rt_pair.put(1, mix_attention(rt_tensor.get(rt0)));
        case 10: return rt_tensor.put(3, run_gdn(rt_pair.get(rt0)));
        case 11: return rt_tensor.put(4, mixed_scale(rt_pair.get(rt0)));
        case 12: return rt_tensor.put(5, residual(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_tensor.get(rt2)));
        case 13: return rt_tensor.put(6, project_output());
        case 14: return rt_tensor.put(7, bound_scale());
        case 15: return rt_tensor.put(8, residual(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_tensor.get(rt2)));
        case 16: return rt_pair.put(2, mix_mlp(rt_tensor.get(rt0)));
        case 17: return rt_tensor.put(9, expert_output(rt_tensor.get(rt0), rt_pair.get(rt1)));
        case 18: capture_body(rt_tensor.get(rt0), rt1); return 0;
        case 19: finish(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_layer, rt_args, rt_call)));
}
