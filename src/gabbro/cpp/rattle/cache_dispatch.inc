// Rattle-Metal cache_dispatch.rt SHA-256 5321cdd698bc99103a719cd96d3590c069947fbbba919e78d283857311974858
{
    const unsigned rt_args[] = {unsigned(index), unsigned(reuse), unsigned(count), unsigned(capacity), unsigned(heads), unsigned(width)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: write_grid(rt0, rt1, rt2, rt3); return 0;
        case 1: write_grid(rt0, rt1, rt2, rt3); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_cache_dispatch, rt_args, rt_call);
}
