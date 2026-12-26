// Rattle-Metal ple_lookup.rt SHA-256 ead9e46faee300720ea7913e458c628dee732a3c184f834c4690706784278f4a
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
        case 8: copy_slot(unsigned(rt0), rt1, rt2); return 0;
        case 9: return part_end(unsigned(rt0));
        case 10: return part_end(unsigned(rt0));
        case 11: fill_slot(unsigned(rt0), rt1, unsigned(rt2), rt3, rt4); return 0;
        case 12: copy_slot(unsigned(rt0), rt1, rt2); return 0;
        case 13: queue_row(unsigned(rt0), rt1, unsigned(rt2), rt3, unsigned(rt4)); return 0;
        case 14: return order_rows();
        case 15: return row_key(unsigned(rt0));
        case 16: return row_key(unsigned(rt0));
        case 17: return row_page(unsigned(rt0));
        case 18: return row_page(unsigned(rt0));
        case 19: start_run(unsigned(rt0)); return 0;
        case 20: assign_row(unsigned(rt0), unsigned(rt1)); return 0;
        case 21: fetch_runs(); return 0;
        case 22: scatter_rows(); return 0;
        case 23: publish_history(unsigned(rt0), unsigned(rt1), unsigned(rt2)); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_ple_lookup, rt_args, rt_call);
}
