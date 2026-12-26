// Rattle-Metal label_layout.rt SHA-256 51c2b8f5e2eb72c8f19ad2496e5d02f45648ee8467c42d3919167220cf998a5c
{
    const unsigned rt_args[] = {unsigned(n)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: invalid_labels(); return 0;
        case 1: return score_count();
        case 2: return label(unsigned(rt0));
        case 3: invalid_labels(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_label_layout, rt_args, rt_call);
}
