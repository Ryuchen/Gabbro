// Rattle-Metal ane_shared_tiles.rt SHA-256 7bdc2a665d5f3942f6ddb378773daab880f06f1fd8a40be880bd9cb77fbd8cf0
{
    const unsigned rt_args[] = {unsigned(rows), unsigned(width), unsigned(slots)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: launch_tile(rt0, rt1); return 0;
        case 1: submit_routed(); return 0;
        case 2: merge_tile(rt0); return 0;
        case 3: complete_group(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_ane_shared_tiles, rt_args, rt_call);
}
