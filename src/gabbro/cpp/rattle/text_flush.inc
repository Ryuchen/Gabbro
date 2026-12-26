// Rattle-Metal text_flush.rt SHA-256 8dbfcf70e1c2a37d7397354ba1c6ae49abf7c9c27b268ce4082c9a90d912fb08
{
    const unsigned rt_args[] = {unsigned(length), unsigned(count), unsigned(finalizing)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return find_stop(rt0);
        case 1: return stop_length(rt0);
        case 2: return suffix_matches(rt0, rt1, rt2);
        case 3: return byte_at(rt0);
        case 4: return byte_at(rt0);
        case 5: replacement(); return 0;
        case 6: append_valid(rt0, rt1); return 0;
        case 7: consume(rt0); return 0;
        case 8: consume(rt0); return 0;
        case 9: publish_piece(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_text_flush, rt_args, rt_call);
}
