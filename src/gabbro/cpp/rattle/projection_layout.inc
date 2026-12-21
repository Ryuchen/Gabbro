// Rattle-Metal projection_layout.rt SHA-256 dccb513d090491f8ce23e39dc613233a1dc9a95a0c490f1796e260ed9806b0b0
{
    const unsigned rt_args[] = {unsigned(k), unsigned(n), unsigned(group), unsigned(bits), unsigned(routed), unsigned(hc)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return format_matches(rt0, rt1);
        case 1: return weight_matches(rt0, rt1, rt2);
        case 2: return scales_match(rt0, rt1, rt2);
        case 3: return biases_match(rt0, rt1, rt2);
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_projection_layout, rt_args, rt_call);
}
