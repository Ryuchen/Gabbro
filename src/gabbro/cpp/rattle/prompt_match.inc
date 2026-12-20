// Rattle-Metal prompt_match.rt SHA-256 a4d5715649da15a36060c7ea882a35e5f42c048940951ce5cfcfafe7adcc154d
{
    const unsigned rt_args[] = {unsigned(n), unsigned(count), unsigned(size), unsigned(limit), unsigned(minimum)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return candidate(rt0);
        case 1: return same(rt0, rt1);
        case 2: return source_token(rt0);
        case 3: append_token(rt0); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_prompt_match, rt_args, rt_call);
}
