// Rattle-Metal router_layout.rt SHA-256 5f2d9705476eb4ac601244ba8bea99d8d72e1d006f567438dfe490a52f995867
{
    rattle::Slots<A, 6> rt_tensor;
    const unsigned rt_args[] = {unsigned(rows)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_tensor.put(0, route_one());
        case 1: return rt_tensor.put(1, route_prompt(rt0, rt1, rt2));
        case 2: return rt_tensor.put(2, route_tiles(rt0));
        case 3: return rt_tensor.put(3, route_tiles(rt0));
        case 4: return rt_tensor.put(4, route_tiles(rt0));
        case 5: return rt_tensor.put(5, route_tiles(rt0));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_router_layout, rt_args, rt_call)));
}
