// Rattle-Metal expert_layout.rt SHA-256 c296f65a17d0b7563bf93cf9e787fead18eb2df2a3b2c4b4e20aba90fb2ee980
{
    rattle::Slots<A, 10> rt_tensor;
    rattle::Slots<std::vector<A>, 1> rt_list;
    rt_tensor.put(0, x);
    rt_tensor.put(1, idx);
    const unsigned rt_args[] = {0, 1, unsigned(rows)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: group_tokens(); return 0;
        case 1: return rt_list.put(0, blocks_at(rt0, rt1));
        case 2: return rt_tensor.put(2, layout_item(rt0));
        case 3: return rt_tensor.put(3, matrix_gate(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_list.get(rt2)));
        case 4: return rt_tensor.put(4, matrix_down(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_list.get(rt2)));
        case 5: bind_output(rt_tensor.get(rt0)); return 0;
        case 6: order_tokens(); return 0;
        case 7: return rt_tensor.put(5, layout_item(rt0));
        case 8: return rt_tensor.put(6, layout_item(rt0));
        case 9: return rt_tensor.put(7, row_product(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_tensor.get(rt2), rt3));
        case 10: return rt_tensor.put(8, swiglu(rt_tensor.get(rt0)));
        case 11: return rt_tensor.put(9, row_product(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_tensor.get(rt2), rt3));
        case 12: bind_output(rt_tensor.get(rt0)); return 0;
        case 13: bind_scores(); return 0;
        case 14: bind_inverse(rt0); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_expert_layout, rt_args, rt_call);
}
