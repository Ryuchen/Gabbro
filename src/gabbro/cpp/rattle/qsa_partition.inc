// Rattle-Metal qsa_partition.rt SHA-256 e8561230a8354ce480f5da51ec99059ae3e1018930fed797a1a906ddae781f86
{
    const unsigned rt_args[] = {unsigned(rows), unsigned(tiles)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: add_offset(rt0); return 0;
        case 1: add_offset(rt0); return 0;
        case 2: add_offset(rt0); return 0;
        case 3: select_local(rt0, rt1); return 0;
        case 4: merge_local(rt0); return 0;
        case 5: select_all(rt0); return 0;
        case 6: build_index(rt0); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_qsa_partition, rt_args, rt_call);
}
