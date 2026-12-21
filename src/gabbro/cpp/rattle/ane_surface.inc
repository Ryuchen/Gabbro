// Rattle-Metal ane_surface.rt SHA-256 6d45fd593736b6b0527563d241dd9162877c6fa9de476f251237c44e19f97467
{
    const unsigned rt_args[] = {unsigned(rows), unsigned(channels), unsigned(width), unsigned(neon)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: transfer_piece(rt0, rt1, rt2); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_ane_surface, rt_args, rt_call);
}
