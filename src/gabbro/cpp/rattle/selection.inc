// Rattle-Metal selection.rt SHA-256 7bc64ad459f17885e86cc240087e453ad10cfc8a7c0db401c123543ecfb95685
{
    rattle::Slots<A, 9> rt_tensor;
    rattle::Slots<std::optional<A>, 4> rt_mask;
    rt_tensor.put(0, qk);
    const unsigned rt_args[] = {0, unsigned(start), unsigned(n), unsigned(multimodal)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_tensor.put(1, append_index(rt_tensor.get(rt0)));
        case 1: return rt_mask.put(0, no_mask());
        case 2: return rt_tensor.put(2, query_norm(rt_tensor.get(rt0)));
        case 3: return rt_tensor.put(3, rotate_query(rt_tensor.get(rt0)));
        case 4: return rt_tensor.put(4, key_rows(rt_tensor.get(rt0)));
        case 5: return rt_tensor.put(5, key_norm(rt_tensor.get(rt0)));
        case 6: return rt_tensor.put(6, key_heads(rt_tensor.get(rt0)));
        case 7: return rt_tensor.put(7, rotate_keys(rt_tensor.get(rt0)));
        case 8: return rt_tensor.put(8, scores(rt_tensor.get(rt0), rt_tensor.get(rt1)));
        case 9: return rt_mask.put(1, partition(rt_tensor.get(rt0)));
        case 10: count_rows(rt0); return 0;
        case 11: return rt_mask.put(2, top_blocks(rt_tensor.get(rt0)));
        case 12: return rt_mask.put(3, sparse_mask(rt_tensor.get(rt0)));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_mask.get(rattle::run(rattle::rattle_selection, rt_args, rt_call)));
}
