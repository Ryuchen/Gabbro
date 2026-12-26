// Rattle-Metal snapshot_valid.rt SHA-256 c40abbb2c802eafa73279178404b60369f89e0b90f343f208284c8804b87bb82
{
    const unsigned rt_args[] = {unsigned(depth), unsigned(hidden)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return has_keys(rt0);
        case 1: return has_values(rt0);
        case 2: return has_conv(rt0);
        case 3: return has_state(rt0);
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_snapshot_valid, rt_args, rt_call);
}
