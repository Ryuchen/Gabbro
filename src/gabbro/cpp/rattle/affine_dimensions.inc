// Rattle-Metal affine_dimensions.rt SHA-256 ad54aaca3cb1e412efa94e1f562b8db2fb05093c76744a7b32940e1b43ceecfc
{
    const unsigned rt_args[] = {unsigned(k), unsigned(n), unsigned(group), unsigned(bits), unsigned(decode)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return packed_shape(rt0);
        case 1: return parameter_shape(rt0);
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_affine_dimensions, rt_args, rt_call);
}
