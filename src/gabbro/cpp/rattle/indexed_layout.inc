// Rattle-Metal indexed_layout.rt SHA-256 771225e53d4ebcecfa050b74801d83d1afbcc01bdf74a9463183e92aefa92c6f
{
    const unsigned rt_args[] = {unsigned(rows), unsigned(offset)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: set_layout(rt0, rt1); return 0;
        case 1: set_layout(rt0, rt1); return 0;
        case 2: return key_stride(rt0);
        case 3: set_layout(rt0, rt1); return 0;
        case 4: return key_stride(rt0);
        case 5: set_layout(rt0, rt1); return 0;
        case 6: return value_stride(rt0);
        case 7: set_layout(rt0, rt1); return 0;
        case 8: return value_stride(rt0);
        case 9: set_layout(rt0, rt1); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_indexed_layout, rt_args, rt_call);
}
