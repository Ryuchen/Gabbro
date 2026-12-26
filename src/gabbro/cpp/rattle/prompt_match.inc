// Rattle-Metal prompt_match.rt SHA-256 37278bd3763cb398b5d34a0e1161d9c74787e772ee770c7bf5dddd2822f355d3
{
    const unsigned rt_args[] = {unsigned(n), unsigned(size), unsigned(limit), unsigned(indexed)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: index_source(rt0, rt1); return 0;
        case 1: mark_indexed(rt0); return 0;
        case 2: return find_matches(rt0);
        case 3: return candidate(rt0);
        case 4: return same(rt0, rt1);
        case 5: return source_token(rt0);
        case 6: append_token(rt0); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_prompt_match, rt_args, rt_call);
}
