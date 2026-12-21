// Rattle-Metal adapter_layout.rt SHA-256 cbcf398a3a9dd0f95f9376f7939d57bb236c5f89d50481c0a22d3f9fc7a813f9
{
    const unsigned rt_args[] = {unsigned(rows), unsigned(columns), unsigned(transpose), unsigned(scaled)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t rt1, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return std::bit_cast<uint64_t>(double(input_value(rt0)));
        case 1: return std::bit_cast<uint64_t>(double(factor()));
        case 2: store_scaled(rt0, std::bit_cast<double>(rt1)); return 0;
        case 3: copy_value(rt0, rt1); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_adapter_layout, rt_args, rt_call);
}
