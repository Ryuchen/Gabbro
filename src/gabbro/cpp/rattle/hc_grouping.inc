// Rattle-Metal hc_grouping.rt SHA-256 6d2cf5df236865fc7a62f2ca223fd564f139d0a06f17acde3f84a08ec0564e0e
{
    rattle::Slots<A, 1> rt_tensor;
    const unsigned rt_args[] = {unsigned(half)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t rt1, uint64_t rt2, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return elements();
        case 1: bind_half(unsigned(rt0)); return 0;
        case 2: bind_float(unsigned(rt0)); return 0;
        case 3: return rt_tensor.put(0, result(unsigned(rt0), unsigned(rt1), unsigned(rt2)));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_hc_grouping, rt_args, rt_call)));
}
