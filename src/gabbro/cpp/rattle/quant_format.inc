// Rattle-Metal quant_format.rt SHA-256 8c921f165e8df5b1e7548cf69e972dac6f72e57df5f5cd7452726745291b9fa1
{
    const unsigned rt_args[] = {unsigned(renamed)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return lookup_stored();
        case 1: return lookup_canonical();
        case 2: use_default(); return 0;
        case 3: return weight_bits();
        case 4: return group_size();
        case 5: return affine_mode();
        case 6: record_format(rt0, rt1); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_quant_format, rt_args, rt_call);
}
