// Rattle-Metal qsa_layout.rt SHA-256 53990c0c335f10ad53e6a2fbae7cebff41a527e6cfd390ec90cbbb219c246360
{
    const unsigned rt_args[] = {unsigned(capacity), unsigned(parts)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: invalid_partition(); return 0;
        case 1: invalid_partition(); return 0;
        case 2: set_partition(rt0, rt1, rt2, rt3); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_qsa_layout, rt_args, rt_call);
}
