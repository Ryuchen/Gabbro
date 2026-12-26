// Rattle-Metal vocabulary.rt SHA-256 d70515ba797ee27fc193dcef7119dfea586e37b0ddb592dbe9420e787db8d7c6
{
    const unsigned rt_args[] = {unsigned(expected)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return read_entry();
        case 1: publish_entry(); return 0;
        case 2: return vocabulary_size();
        case 3: invalid_vocabulary(); return 0;
        case 4: return open_specials();
        case 5: missing_specials(); return 0;
        case 6: return next_special();
        case 7: publish_special(); return 0;
        case 8: return start_matches(rt0);
        case 9: return close_matches(rt0);
        case 10: wrong_template(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_vocabulary, rt_args, rt_call);
}
