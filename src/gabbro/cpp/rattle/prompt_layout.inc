// Rattle-Metal prompt_layout.rt SHA-256 39f265cada3810070f8d1f5d30721110f7f5cd8b30d19bdb50750d7b1aa6ba9f
{
    rattle::Slots<A, 4> rt_tensor;
    const unsigned rt_args[] = {unsigned(n), unsigned(len), unsigned(projected), unsigned(pitch), unsigned(masked_input)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned rt4, unsigned rt5) -> unsigned {
        switch (rt_op) {
        case 0: return rt_tensor.put(0, product_layout(rt0, rt1));
        case 1: return rt_tensor.put(1, query_product(rt_tensor.get(rt0), rt1, rt2, rt3, rt4));
        case 2: return rt_tensor.put(2, probabilities(rt_tensor.get(rt0), rt_tensor.get(rt1), rt2, rt3));
        case 3: return rt_tensor.put(3, value_product(rt_tensor.get(rt0), rt_tensor.get(rt1), rt2, rt3, rt4, rt5));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_prompt_layout, rt_args, rt_call)));
}
