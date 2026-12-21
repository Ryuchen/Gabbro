// Rattle-Metal snapshot_slots.rt SHA-256 1bf12e4ab6b28de736cd4bdb302c54f131e68875e50c2ee8fe56bf5390b68b65
{
    const unsigned rt_args[] = {unsigned(depth), unsigned(tokens), unsigned(stride)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: select_draft(unsigned(rt0)); return 0;
        case 1: select_layer(unsigned(rt0)); return 0;
        case 2: return keys(unsigned(rt0));
        case 3: return values(unsigned(rt0));
        case 4: return convolution(unsigned(rt0));
        case 5: return state(unsigned(rt0));
        case 6: return index(unsigned(rt0));
        case 7: return ple_slot(unsigned(rt0));
        case 8: return hidden_slot(unsigned(rt0));
        case 9: set_bytes(rt0); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_snapshot_slots, rt_args, rt_call);
}
