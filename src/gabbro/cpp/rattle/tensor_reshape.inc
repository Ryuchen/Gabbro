// Rattle-Metal tensor_reshape.rt SHA-256 a5fd955e97f1d6c0df53e062acb0ce7d7a4eb95c23a0e67f7a3b3eaecbd69dee
{
    const unsigned rt_args[] = {unsigned(rank)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t rt1, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return dimension(unsigned(rt0));
        case 1: invalid_shape(); return 0;
        case 2: invalid_shape(); return 0;
        case 3: return elements();
        case 4: invalid_shape(); return 0;
        case 5: infer_axis(unsigned(rt0), rt1); return 0;
        case 6: incompatible(); return 0;
        case 7: return same_shape();
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_tensor_reshape, rt_args, rt_call);
}
