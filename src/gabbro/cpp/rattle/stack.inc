// Rattle-Metal stack.rt SHA-256 801c22d8ca77c3e11826d30490fbf4ef8a53d60a28fbb4b683aa06bff58c9ebb
{
    rattle::Slots<A, 3> rt_tensor;
    rt_tensor.put(0, input);
    const unsigned rt_args[] = {0, unsigned(depth), unsigned(width), unsigned(record), unsigned(capture_flash)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return has_ple(rt0);
        case 1: return rt_tensor.put(1, inject_ple(rt0, rt_tensor.get(rt1)));
        case 2: return rt_tensor.put(2, run_layer(rt0, rt_tensor.get(rt1)));
        case 3: return flash_tap(rt0);
        case 4: capture_hidden(rt_tensor.get(rt0)); return 0;
        case 5: return is_attention(rt0);
        case 6: submit(rt_tensor.get(rt0)); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_stack, rt_args, rt_call)));
}
