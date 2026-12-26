// Rattle-Metal attention.rt SHA-256 dedd888fd4988713838f53073810c48ccdf693b9926396764fe9c995a099a3d9
{
    rattle::Slots<A, 23> rt_tensor;
    rattle::Slots<std::optional<A>, 1> rt_mask;
    rt_tensor.put(0, query);
    rt_tensor.put(1, key);
    rt_tensor.put(2, value);
    rt_tensor.put(3, index);
    const unsigned rt_args[] = {0, 1, 2, 3, unsigned(n), unsigned(offset), unsigned(packed), unsigned(joint)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_tensor.put(4, rotary_query(rt_tensor.get(rt0)));
        case 1: return rt_tensor.put(5, rotary_key(rt_tensor.get(rt0)));
        case 2: return rt_tensor.put(6, pack_kv(rt_tensor.get(rt0)));
        case 3: return rt_tensor.put(7, append_keys(rt_tensor.get(rt0), rt1));
        case 4: return rt_tensor.put(8, value_heads(rt_tensor.get(rt0), rt1, rt2));
        case 5: return rt_tensor.put(9, pack_kv(rt_tensor.get(rt0)));
        case 6: return rt_tensor.put(10, append_values(rt_tensor.get(rt0), rt1));
        case 7: return rt_mask.put(0, select_mask(rt_tensor.get(rt0), rt_tensor.get(rt1)));
        case 8: return rt_tensor.put(11, small(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_tensor.get(rt2), rt_mask.get(rt3)));
        case 9: return rt_tensor.put(12, gate_heads(rt_tensor.get(rt0), rt_tensor.get(rt1)));
        case 10: return rt_tensor.put(13, full(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_tensor.get(rt2)));
        case 11: return rt_tensor.put(14, gate_heads(rt_tensor.get(rt0), rt_tensor.get(rt1)));
        case 12: return indexed(rt_mask.get(rt0));
        case 13: return rt_tensor.put(15, sparse(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_tensor.get(rt2), rt_mask.get(rt3)));
        case 14: return rt_tensor.put(16, gate_heads(rt_tensor.get(rt0), rt_tensor.get(rt1)));
        case 15: return has_mask(rt_mask.get(rt0));
        case 16: return key_size(rt_tensor.get(rt0), rt1);
        case 17: return rt_tensor.put(17, split_heads(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_tensor.get(rt2)));
        case 18: return rt_tensor.put(18, gate_heads(rt_tensor.get(rt0), rt_tensor.get(rt1)));
        case 19: return rt_tensor.put(19, prompt_heads(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_tensor.get(rt2), rt_mask.get(rt3)));
        case 20: return rt_tensor.put(20, gate_heads(rt_tensor.get(rt0), rt_tensor.get(rt1)));
        case 21: return rt_tensor.put(21, prompt_heads(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_tensor.get(rt2), rt_mask.get(rt3)));
        case 22: return rt_tensor.put(22, gate_heads(rt_tensor.get(rt0), rt_tensor.get(rt1)));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_attention, rt_args, rt_call)));
}
