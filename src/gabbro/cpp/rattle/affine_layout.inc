// Rattle-Metal affine_layout.rt SHA-256 a82485f03bec978d6a5e792e973befb5a0c64e204f6f18e6d5b2eb9ab7358345
{
    rattle::Slots<AffineLayout, 1> rt_affine;
    const unsigned rt_args[] = {unsigned(inputs), unsigned(outputs), unsigned(bits), unsigned(group), unsigned(n)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_affine.put(0, schedule(rt0, rt1, rt2, rt3));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_affine.get(rattle::run(rattle::rattle_affine_layout, rt_args, rt_call)));
}
