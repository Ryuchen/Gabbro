// Rattle-Metal norm_schedule.rt SHA-256 43d1664b5b91a654a1f2bbbb2442236a5f26987563c5d4325e7b46f0de281c8f
{
    const unsigned rt_args[] = {unsigned(total)};
    auto rt_call = [&](unsigned rt_op, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return half_input();
        case 1: return is_weight();
        case 2: return is_norm();
        case 3: return is_vision();
        case 4: return elements();
        case 5: return float_input();
        case 6: shift_half(); return 0;
        case 7: shift_float(); return 0;
        case 8: advance(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_norm_schedule, rt_args, rt_call);
}
