// Rattle-Metal qsa_blocks.rt SHA-256 4bc49808472497accf86791fe9693cdfa5a9cc1277aecb7ab0f064d881cf2942
{
    rattle::Slots<A, 2> rt_tensor;
    const unsigned rt_args[] = {unsigned(n), unsigned(offset), unsigned(ordered)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_tensor.put(0, choose_blocks(rt0, rt1));
        case 1: return rt_tensor.put(1, order_blocks(rt_tensor.get(rt0)));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_qsa_blocks, rt_args, rt_call)));
}
