// Rattle-Metal history_rows.rt SHA-256 c08cb6a5283f3b0c9124152c1397e50dde9801342ed7806982c20de9992d9ef0
{
    rattle::Slots<A, 2> rt_tensor;
    const unsigned rt_args[] = {unsigned(keep)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_tensor.put(0, keep_rows(rt0, rt1));
        case 1: return rt_tensor.put(1, combine_rows(rt0, rt1));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_history_rows, rt_args, rt_call)));
}
