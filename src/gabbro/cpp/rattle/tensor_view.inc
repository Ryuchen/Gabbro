// Rattle-Metal tensor_view.rt SHA-256 4e55c23f2032e2bb6ce2ab4ce0ad8df81ce287dbaa266c6208375d612a5612fc
{
    const unsigned rt_args[] = {unsigned(rank)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return dimension(unsigned(rt0));
        case 1: return canonical_stride(unsigned(rt0));
        case 2: return view_stride(unsigned(rt0));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_tensor_view, rt_args, rt_call);
}
