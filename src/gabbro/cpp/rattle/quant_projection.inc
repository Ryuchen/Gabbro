// Rattle-Metal quant_projection.rt SHA-256 ecc285995c91d223bfe8156eddce354075742517eeb6d58df6b6621f593e0384
{
    rattle::Slots<A, 4> rt_tensor;
    const unsigned rt_args[] = {unsigned(m), unsigned(n), unsigned(k), unsigned(group), unsigned(verifying)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_tensor.put(0, affine());
        case 1: return rt_tensor.put(1, striped());
        case 2: return rt_tensor.put(2, affine());
        case 3: return rt_tensor.put(3, tiled(rt0));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_quant_projection, rt_args, rt_call)));
}
