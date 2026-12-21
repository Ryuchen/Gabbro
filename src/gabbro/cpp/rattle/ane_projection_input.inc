// Rattle-Metal ane_projection_input.rt SHA-256 142e7d4edce6d7e28324270d0bb0926cf7fa86d2fec59fb876722b75537787c1
{
    rattle::Slots<A, 6> rt_tensor;
    const unsigned rt_args[] = {unsigned(accelerated), unsigned(rows)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_tensor.put(0, normalized_token());
        case 1: return rt_tensor.put(1, normalized_hidden());
        case 2: return state_rows(rt_tensor.get(rt0));
        case 3: invalid_alignment(); return 0;
        case 4: return rt_tensor.put(2, embedding_ane(rt_tensor.get(rt0)));
        case 5: return rt_tensor.put(3, embedding_gpu(rt_tensor.get(rt0)));
        case 6: return rt_tensor.put(4, hidden_projection(rt_tensor.get(rt0), rt1));
        case 7: return rt_tensor.put(5, add_projection(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_tensor.get(rt2)));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_ane_projection_input, rt_args, rt_call)));
}
