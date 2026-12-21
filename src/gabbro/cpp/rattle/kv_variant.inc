// Rattle-Metal kv_variant.rt SHA-256 fb262cb110295b70d76122a45549c5b42477981f09d899835993eec7401902e6
{
    const unsigned rt_args[] = {unsigned(pitch)};
    auto rt_call = [&](unsigned rt_op, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: packed_rows(); return 0;
        case 1: plain_rows(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_kv_variant, rt_args, rt_call);
}
