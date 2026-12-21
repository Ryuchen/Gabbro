// Rattle-Metal route_output.rt SHA-256 169a3a099c274edda4a7e68121427cbf0952c7e43777113426fefd3b629d15e1
{
    rattle::Slots<A, 1> rt_tensor;
    const unsigned rt_args[] = {unsigned(count)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: bind_expert(rt0); return 0;
        case 1: bind_expert(rt0); return 0;
        case 2: bind_expert(rt0); return 0;
        case 3: bind_shared(); return 0;
        case 4: bind_gate(); return 0;
        case 5: return rt_tensor.put(0, combine(rt0, rt1, rt2));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_route_output, rt_args, rt_call)));
}
