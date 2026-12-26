// Rattle-Metal affine_bind.rt SHA-256 079c5c525b304b30f38a741760364124810912bbe4c7d02ed3c35120ddd4a73d
{
    const unsigned rt_args[] = {unsigned(count)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: bind_weight(rt0); return 0;
        case 1: bind_scales(rt0); return 0;
        case 2: bind_biases(rt0); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_affine_bind, rt_args, rt_call);
}
