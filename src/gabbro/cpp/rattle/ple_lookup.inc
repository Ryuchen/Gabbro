// Rattle-Metal ple_lookup.rt SHA-256 cc36506272bb466d09c2caacf4925ceee56f72a9c182d267b557cdc0ae37437f
{
    const unsigned rt_args[] = {unsigned(count), unsigned(prev), unsigned(older), unsigned(parts_count)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t rt1, uint64_t rt2, uint64_t rt3, uint64_t rt4, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: allocate_rows(unsigned(rt0), unsigned(rt1), unsigned(rt2), unsigned(rt3)); return 0;
        case 1: return multiplier(unsigned(rt0));
        case 2: return multiplier(unsigned(rt0));
        case 3: return multiplier(unsigned(rt0));
        case 4: return next_id(unsigned(rt0));
        case 5: return head_offset(unsigned(rt0));
        case 6: return vocabulary(unsigned(rt0));
        case 7: return cached_key(unsigned(rt0));
        case 8: return part_end(unsigned(rt0));
        case 9: return part_end(unsigned(rt0));
        case 10: fill_slot(unsigned(rt0), rt1, unsigned(rt2), rt3, rt4); return 0;
        case 11: copy_slot(unsigned(rt0), rt1, rt2); return 0;
        case 12: publish_history(unsigned(rt0), unsigned(rt1), unsigned(rt2)); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_ple_lookup, rt_args, rt_call);
}
