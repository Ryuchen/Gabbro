// Rattle-Metal prefix_store.rt SHA-256 2d39afb1ff8ab707eb4c15ee89e1732fb7a1ba65e7705b041be602130894b5bb
{
    const unsigned rt_args[] = {unsigned(enabled), unsigned(write_through)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return snapshot_bytes();
        case 1: return prefix_budget();
        case 2: return block_limit();
        case 3: persist_new(); return 0;
        case 4: return hot_bytes();
        case 5: retain_new(rt0); return 0;
        case 6: return hot_bytes();
        case 7: return block_count();
        case 8: persist_oldest(); return 0;
        case 9: return hot_bytes();
        case 10: return oldest_bytes();
        case 11: drop_oldest(rt0); return 0;
        case 12: clear_index(); return 0;
        case 13: return block_count();
        case 14: reindex_next(); return 0;
        case 15: index_new(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_prefix_store, rt_args, rt_call);
}
