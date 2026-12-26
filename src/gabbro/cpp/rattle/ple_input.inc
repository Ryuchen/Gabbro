// Rattle-Metal ple_input.rt SHA-256 3e04f2d3b4885925e822e038d49d137398593b6110e2a7a6e2a580f61cfc36b1
{
    rattle::Slots<A, 3> rt_tensor;
    const unsigned rt_args[] = {unsigned(record), unsigned(pending)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_tensor.put(0, recorded_input(rt0));
        case 1: submit_hidden(); return 0;
        case 2: return rt_tensor.put(1, pending_input());
        case 3: return rt_tensor.put(2, read_input());
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_ple_input, rt_args, rt_call)));
}
