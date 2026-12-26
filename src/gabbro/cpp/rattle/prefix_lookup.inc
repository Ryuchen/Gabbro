// Rattle-Metal prefix_lookup.rt SHA-256 dec6a293d33f8263d54dc359a30aaef7c7b0cc8bc3f4d455adf3ad892e759bd0
{
    const unsigned rt_args[] = {unsigned(length), unsigned(matched), unsigned(disk)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return load_longer(rt0);
        case 1: touch_hot(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_prefix_lookup, rt_args, rt_call);
}
