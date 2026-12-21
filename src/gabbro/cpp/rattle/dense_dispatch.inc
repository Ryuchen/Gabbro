// Rattle-Metal dense_dispatch.rt SHA-256 a1424b67057e00900dd0da4554e200a2889fb45ff35cb2b5c173817379674dee
{
    rattle::Slots<A, 3> rt_tensor;
    const unsigned rt_args[] = {unsigned(m), unsigned(n), unsigned(k), unsigned(verify), unsigned(half_x), unsigned(single_x), unsigned(half_w), unsigned(single_w)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned rt4, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return weight_rank();
        case 1: return input_width();
        case 2: invalid_layout(); return 0;
        case 3: single_result(); return 0;
        case 4: return rt_tensor.put(0, dense_matrix(rt0, rt1, rt2));
        case 5: return rt_tensor.put(1, dispatch(rt0, rt1, rt2, rt3, rt4));
        case 6: return rt_tensor.put(2, dispatch(rt0, rt1, rt2, rt3, rt4));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_dense_dispatch, rt_args, rt_call)));
}
