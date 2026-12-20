// Rattle-Metal attention.rt SHA-256 d2e68c575a5162a3b059015495c0f191f091d4bcd5255e89cd790f802363d43f
{
    rattle::Slots<A, 21> rt_tensor;
    rattle::Slots<std::optional<A>, 1> rt_mask;
    rt_tensor.put(0, query);
    rt_tensor.put(1, key);
    rt_tensor.put(2, value);
    rt_tensor.put(3, index);
    const unsigned rt_args[] = {0, 1, 2, 3, unsigned(n), unsigned(offset), unsigned(packed)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_tensor.put(4, rotary_query(rt_tensor.get(rt0)));
        case 1: return rt_tensor.put(5, rotary_key(rt_tensor.get(rt0)));
        case 2: return rt_tensor.put(6, append_keys(rt_tensor.get(rt0)));
        case 3: return rt_tensor.put(7, value_heads(rt_tensor.get(rt0)));
        case 4: return rt_tensor.put(8, append_values(rt_tensor.get(rt0)));
        case 5: return rt_mask.put(0, select_mask(rt_tensor.get(rt0), rt_tensor.get(rt1)));
        case 6: return rt_tensor.put(9, small(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_tensor.get(rt2), rt_mask.get(rt3)));
        case 7: return rt_tensor.put(10, gate_heads(rt_tensor.get(rt0), rt_tensor.get(rt1)));
        case 8: return rt_tensor.put(11, full(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_tensor.get(rt2)));
        case 9: return rt_tensor.put(12, gate_heads(rt_tensor.get(rt0), rt_tensor.get(rt1)));
        case 10: return indexed(rt_mask.get(rt0));
        case 11: return rt_tensor.put(13, sparse(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_tensor.get(rt2), rt_mask.get(rt3)));
        case 12: return rt_tensor.put(14, gate_heads(rt_tensor.get(rt0), rt_tensor.get(rt1)));
        case 13: return can_split(rt_mask.get(rt0), rt_tensor.get(rt1));
        case 14: return rt_tensor.put(15, split_heads(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_tensor.get(rt2)));
        case 15: return rt_tensor.put(16, gate_heads(rt_tensor.get(rt0), rt_tensor.get(rt1)));
        case 16: return rt_tensor.put(17, prompt_heads(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_tensor.get(rt2), rt_mask.get(rt3)));
        case 17: return rt_tensor.put(18, gate_heads(rt_tensor.get(rt0), rt_tensor.get(rt1)));
        case 18: return rt_tensor.put(19, prompt_heads(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_tensor.get(rt2), rt_mask.get(rt3)));
        case 19: return rt_tensor.put(20, gate_heads(rt_tensor.get(rt0), rt_tensor.get(rt1)));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_attention, rt_args, rt_call)));
}
