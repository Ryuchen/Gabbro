// Rattle-Metal random_word.rt SHA-256 4849f87275d55bf86db882ecc74dd031c92d4a2cc5a1eb84e9e2fefce5990bf9
{
    const unsigned rt_args[] = {unsigned(index), unsigned(count)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return word_at(rt0);
        case 1: return word_at(rt0);
        case 2: return word_at(rt0);
        case 3: replace_word(rt0, rt1); return 0;
        case 4: advance_index(rt0); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_random_word, rt_args, rt_call);
}
