// Rattle-Metal sample_rank.rt SHA-256 4d007ecf8b6a5bd28cbdd3ccf6cd8c9c8d8afe2b9f8d621f363fa46c2ac2e1be
{
    const unsigned rt_args[] = {unsigned(width), unsigned(k), unsigned(constrained)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: invalid_count(); return 0;
        case 1: resize_candidates(rt0); return 0;
        case 2: save_id(rt0, rt1); return 0;
        case 3: adjust_heap(rt0, rt1, rt2, rt3); return 0;
        case 4: adjust_heap(rt0, rt1, rt2, rt3); return 0;
        case 5: return read_id(rt0);
        case 6: return precedes(rt0, rt1);
        case 7: save_id(rt0, rt1); return 0;
        case 8: adjust_heap(rt0, rt1, rt2, rt3); return 0;
        case 9: return read_id(rt0);
        case 10: return viable(rt0);
        case 11: adjust_heap(rt0, rt1, rt2, rt3); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_sample_rank, rt_args, rt_call);
}
