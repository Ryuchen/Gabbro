// Rattle-Metal workspace_pool.rt SHA-256 d5ee8eefc6a059c41df4d9784c864843146708aad3adbcd5bd99e9b24e4d6ce6
{
    const unsigned rt_args[] = {unsigned(grow)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return requested_bytes();
        case 1: return select_pool(rt0);
        case 2: allocate_workspace(rt0); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_workspace_pool, rt_args, rt_call);
}
