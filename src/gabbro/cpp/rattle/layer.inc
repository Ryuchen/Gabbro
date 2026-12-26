// Rattle-Metal layer.rt SHA-256 b30a773753c957390f1d7db34e4aacbf2248cb83bb0a1cfd4bda27bc64f4f053
{
    rattle::Slots<A, 14> rt_tensor;
    rattle::Slots<std::vector<A>, 3> rt_list;
    rattle::Slots<std::pair<A,A>, 3> rt_pair;
    rt_tensor.put(0, h);
    const unsigned rt_args[] = {0, unsigned(linear), unsigned(trace), unsigned(split), unsigned(recorded), unsigned(projected), unsigned(fuse)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned rt4, unsigned rt5) -> unsigned {
        switch (rt_op) {
        case 0: return rt_list.put(0, replay_heads(rt_tensor.get(rt0)));
        case 1: bind_attention(rt_list.get(rt0), rt1, rt2, rt3, rt4, rt5); return 0;
        case 2: return rt_list.put(1, capture_heads(rt_tensor.get(rt0)));
        case 3: bind_attention(rt_list.get(rt0), rt1, rt2, rt3, rt4, rt5); return 0;
        case 4: return rt_pair.put(0, mix_attention(rt_tensor.get(rt0)));
        case 5: return rt_tensor.put(1, run_attention(rt_tensor.get(rt0), rt_pair.get(rt1)));
        case 6: bind_hidden(rt_tensor.get(rt0)); return 0;
        case 7: bind_state(); return 0;
        case 8: return rt_list.put(2, replay_body());
        case 9: restore_state(rt_list.get(rt0)); return 0;
        case 10: return rt_tensor.put(2, hidden_output(rt_list.get(rt0), rt1));
        case 11: return rt_pair.put(1, mix_attention(rt_tensor.get(rt0)));
        case 12: return rt_tensor.put(3, run_gdn(rt_pair.get(rt0)));
        case 13: return rt_tensor.put(4, mixed_scale(rt_pair.get(rt0)));
        case 14: return rt_tensor.put(5, residual(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_tensor.get(rt2)));
        case 15: return rt_tensor.put(6, write_output(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_tensor.get(rt2)));
        case 16: return rt_tensor.put(7, project_output(rt0));
        case 17: return rt_tensor.put(8, bound_scale(rt0));
        case 18: return rt_tensor.put(9, residual(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_tensor.get(rt2)));
        case 19: return rt_pair.put(2, mix_mlp(rt_tensor.get(rt0)));
        case 20: return rt_tensor.put(10, fused_output(rt_tensor.get(rt0), rt_pair.get(rt1)));
        case 21: return rt_tensor.put(11, expert_branch(rt_pair.get(rt0)));
        case 22: return rt_tensor.put(12, mixed_scale(rt_pair.get(rt0)));
        case 23: return rt_tensor.put(13, write_output(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_tensor.get(rt2)));
        case 24: capture_body(rt_tensor.get(rt0), rt1); return 0;
        case 25: finish(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_layer, rt_args, rt_call)));
}
