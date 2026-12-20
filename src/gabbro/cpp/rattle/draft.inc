// Rattle-Metal draft.rt SHA-256 18ecfcb9c4eb85094ea8b9188d408c4bc4b149e8a83049e11f37d34d35b47a15
{
    rattle::Slots<A, 10> rt_tensor;
    rattle::Slots<std::pair<A,A>, 2> rt_pair;
    const unsigned rt_args[] = {unsigned(width), unsigned(start), unsigned(prompt_length), unsigned(multimodal), unsigned(adapted), unsigned(shared)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_tensor.put(0, draft_input(rt0));
        case 1: return rt_pair.put(0, draft_mixer(rt_tensor.get(rt0), rt1, rt2));
        case 2: return rt_tensor.put(1, projected_attention(rt_pair.get(rt0)));
        case 3: return rt_tensor.put(2, draft_residual(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_pair.get(rt2)));
        case 4: return rt_tensor.put(3, prompt_residual(rt_tensor.get(rt0), rt_pair.get(rt1)));
        case 5: return rt_pair.put(1, draft_mixer(rt_tensor.get(rt0), rt1, rt2));
        case 6: return rt_tensor.put(4, fused_draft(rt_pair.get(rt0)));
        case 7: return rt_tensor.put(5, draft_residual(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_pair.get(rt2)));
        case 8: return rt_tensor.put(6, draft_moe(rt_pair.get(rt0), rt1));
        case 9: return rt_tensor.put(7, draft_residual(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_pair.get(rt2)));
        case 10: return rt_tensor.put(8, draft_moe(rt_pair.get(rt0), rt1));
        case 11: return rt_tensor.put(9, draft_write(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_pair.get(rt2)));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_draft, rt_args, rt_call)));
}
