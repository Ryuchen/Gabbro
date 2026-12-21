// Rattle-Metal kv_layout.rt SHA-256 300096a305e95dc8dac4f66a580ad9d5ed0f851a6780e8bfc2cc207fa6baa76a
{
    const unsigned rt_args[] = {unsigned(capacity), unsigned(rows), unsigned(blocks), unsigned(inputs)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return bind_mask(rt0);
        case 1: return bind_mask(rt0);
        case 2: set_layout(rt0, rt1); return 0;
        case 3: set_layout(rt0, rt1); return 0;
        case 4: set_layout(rt0, rt1); return 0;
        case 5: set_layout(rt0, rt1); return 0;
        case 6: return key_stride(rt0);
        case 7: set_layout(rt0, rt1); return 0;
        case 8: return key_stride(rt0);
        case 9: set_layout(rt0, rt1); return 0;
        case 10: return value_stride(rt0);
        case 11: set_layout(rt0, rt1); return 0;
        case 12: return value_stride(rt0);
        case 13: set_layout(rt0, rt1); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_kv_layout, rt_args, rt_call);
}
