// Rattle-Metal dense_dispatch.rt SHA-256 81cbbbd1b6b549c8b5f6002348cac2394b9bf15ede33b532f7dbed8f0444b226
{
    rattle::Slots<A, 4> rt_tensor;
    const unsigned rt_args[] = {unsigned(m), unsigned(n), unsigned(k), unsigned(verify)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_tensor.put(0, dense_tile(rt0));
        case 1: return rt_tensor.put(1, dense_vector(rt0, rt1));
        case 2: return rt_tensor.put(2, dense_vector(rt0, rt1));
        case 3: return rt_tensor.put(3, dense_vector(rt0, rt1));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_dense_dispatch, rt_args, rt_call)));
}
