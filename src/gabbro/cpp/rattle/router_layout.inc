// Rattle-Metal router_layout.rt SHA-256 882d0243cf9b06215693eb6ec2521f02c80012a5b125cde1a1845e427178cec1
{
    rattle::Slots<A, 6> rt_tensor;
    const unsigned rt_args[] = {unsigned(rows)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_tensor.put(0, route_one());
        case 1: return rt_tensor.put(1, route_prompt(rt0, rt1, rt2, rt3));
        case 2: return rt_tensor.put(2, route_tiles(rt0, rt1, rt2));
        case 3: return rt_tensor.put(3, route_tiles(rt0, rt1, rt2));
        case 4: return rt_tensor.put(4, route_tiles(rt0, rt1, rt2));
        case 5: return rt_tensor.put(5, route_tiles(rt0, rt1, rt2));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_router_layout, rt_args, rt_call)));
}
