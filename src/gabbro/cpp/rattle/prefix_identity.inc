// Rattle-Metal prefix_identity.rt SHA-256 f7dee98e61f168bba955cce3fa0eeb649b607322b5e7598d9a516127f7ae711c
{
    const unsigned rt_args[] = {unsigned(enabled)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: begin_identity(); return 0;
        case 1: return select_path(rt0);
        case 2: append_path(); return 0;
        case 3: return collect_files();
        case 4: append_name(rt0); return 0;
        case 5: append_size(rt0); return 0;
        case 6: append_time(rt0); return 0;
        case 7: seal_identity(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_prefix_identity, rt_args, rt_call);
}
