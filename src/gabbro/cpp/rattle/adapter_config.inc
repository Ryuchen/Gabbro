// Rattle-Metal adapter_config.rt SHA-256 87782ce4509eec487d004a2fc469df5e4f6ffdc521e2fde47c970d398efc0e2f
{
    const unsigned rt_args[] = {unsigned(peft), unsigned(quantized), unsigned(rows)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t rt1, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return scale_columns();
        case 1: return group_size();
        case 2: return dense_columns();
        case 3: return left_axis(unsigned(rt0));
        case 4: return left_axis(unsigned(rt0));
        case 5: return right_axis(unsigned(rt0));
        case 6: return right_axis(unsigned(rt0));
        case 7: invalid_dimensions(); return 0;
        case 8: return std::bit_cast<uint64_t>(double(alpha()));
        case 9: return std::bit_cast<uint64_t>(double(adapter_scale()));
        case 10: return finite(std::bit_cast<double>(rt0));
        case 11: invalid_scale(); return 0;
        case 12: install(unsigned(rt0), std::bit_cast<double>(rt1)); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_adapter_config, rt_args, rt_call);
}
