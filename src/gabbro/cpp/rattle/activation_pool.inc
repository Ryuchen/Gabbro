// Rattle-Metal activation_pool.rt SHA-256 3a677d4593541c279a26996149dab574a6be062a63159cb499dfefe3bb933385
{
    const unsigned rt_args[] = {unsigned(matrix), unsigned(rows), unsigned(width), unsigned(slots)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return present(rt0);
        case 1: create_slot(rt0); return 0;
        case 2: return try_slot(rt0);
        case 3: allocate_output(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_activation_pool, rt_args, rt_call);
}
