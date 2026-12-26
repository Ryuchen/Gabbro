// Rattle-Metal quant_projection.rt SHA-256 5bf6a2f99a2caf2df457032a91caf9dcf3d6c67b31b5f3e8d873b19ff87ad4f3
{
    rattle::Slots<A, 5> rt_tensor;
    const unsigned rt_args[] = {unsigned(m), unsigned(n), unsigned(k), unsigned(group), unsigned(verifying), unsigned(activate)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return valid_projection();
        case 1: invalid_layout(); return 0;
        case 2: return rt_tensor.put(0, affine());
        case 3: return rt_tensor.put(1, striped());
        case 4: return rt_tensor.put(2, activated(rt_tensor.get(rt0)));
        case 5: return rt_tensor.put(3, affine());
        case 6: return rt_tensor.put(4, tiled(rt0));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_quant_projection, rt_args, rt_call)));
}
