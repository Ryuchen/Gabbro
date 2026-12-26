// Rattle-Metal qsa_index.rt SHA-256 9cc639ca12243b55019de5cf2721006b0be09bdf7ef85e3bd6a9d0b87f399cbd
{
    rattle::Slots<A, 1> rt_tensor;
    const unsigned rt_args[] = {unsigned(capacity), unsigned(present), unsigned(transform)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: bind_previous(); return 0;
        case 1: bind_empty(); return 0;
        case 2: bind_rows(); return 0;
        case 3: bind_scale(); return 0;
        case 4: bind_frequency(); return 0;
        case 5: return rt_tensor.put(0, output(rt0, rt1));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_qsa_index, rt_args, rt_call)));
}
