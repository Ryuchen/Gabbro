// Rattle-Metal restore.rt SHA-256 818a38cd4d62449fd808561c58a706aa163cdbabafcca2bf852271cd2f53bd8c
{
    const unsigned rt_args[] = {unsigned(depth), unsigned(keep), unsigned(first_row), unsigned(checkpoint)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return has_ple(rt0);
        case 1: restore_ple(rt0, rt1, rt2); return 0;
        case 2: return is_attention(rt0);
        case 3: restore_conv(rt0, rt1, rt2, rt3); return 0;
        case 4: restore_delta(rt0, rt1, rt2); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_restore, rt_args, rt_call);
}
