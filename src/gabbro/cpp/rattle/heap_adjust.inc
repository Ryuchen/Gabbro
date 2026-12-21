// Rattle-Metal heap_adjust.rt SHA-256 dc887cf3f0eaeb7f3fe318ce5ceb7f38662120a37c1f8395cdca2ffb395deb95
{
    const unsigned rt_args[] = {unsigned(start), unsigned(count), unsigned(climb), unsigned(pop)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return read_id(rt0);
        case 1: return read_id(rt0);
        case 2: return read_id(rt0);
        case 3: return precedes(rt0, rt1);
        case 4: return read_id(rt0);
        case 5: return precedes(rt0, rt1);
        case 6: save_id(rt0, rt1); return 0;
        case 7: return read_id(rt0);
        case 8: save_id(rt0, rt1); return 0;
        case 9: return read_id(rt0);
        case 10: return precedes(rt0, rt1);
        case 11: save_id(rt0, rt1); return 0;
        case 12: save_id(rt0, rt1); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_heap_adjust, rt_args, rt_call);
}
