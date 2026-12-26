// Rattle-Metal grammar_select.rt SHA-256 f68c4ac3d1a868de67278936cfe3fd9f78e7cbf2ec0f7c3e12a7b47af00ae99d
{
    const unsigned rt_args[] = {unsigned(complete), unsigned(end_id), unsigned(size)};
    auto rt_call = [&](unsigned rt_op, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return first_viable();
        case 1: exhausted(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_grammar_select, rt_args, rt_call);
}
