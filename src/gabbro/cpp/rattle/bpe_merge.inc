// Rattle-Metal bpe_merge.rt SHA-256 ab7fac0e68dcdb3b2d59ccebdb9bfa0b265e6a9681a65c3914b9e56853dd867a
{
    const unsigned rt_args[] = {unsigned(n)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return whole_token();
        case 1: emit_token(); return 0;
        case 2: allocate_links(); return 0;
        case 3: link(rt0, rt1); return 0;
        case 4: return ranked(rt0, rt1);
        case 5: enqueue(rt0, rt1, rt2); return 0;
        case 6: return pop_candidate();
        case 7: return middle();
        case 8: return endpoint();
        case 9: return following(rt0);
        case 10: return following(rt0);
        case 11: link(rt0, rt1); return 0;
        case 12: invalidate(rt0); return 0;
        case 13: return previous(rt0);
        case 14: return ranked(rt0, rt1);
        case 15: enqueue(rt0, rt1, rt2); return 0;
        case 16: return following(rt0);
        case 17: return ranked(rt0, rt1);
        case 18: enqueue(rt0, rt1, rt2); return 0;
        case 19: return pop_candidate();
        case 20: return following(rt0);
        case 21: emit_piece(rt0, rt1); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_bpe_merge, rt_args, rt_call);
}
