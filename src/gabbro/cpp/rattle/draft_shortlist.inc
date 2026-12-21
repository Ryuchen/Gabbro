// Rattle-Metal draft_shortlist.rt SHA-256 a862d343c11f0b541e3358b50ee46576e71cd08de78c601ff236dff310d6ef6c
{
    const unsigned rt_args[] = {unsigned(prefix), unsigned(length)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return recent_token(rt0);
        case 1: return insert_token(rt0);
        case 2: publish_tokens(); return 0;
        case 3: pad_last(); return 0;
        case 4: save_layout(rt0, rt1, rt2); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_draft_shortlist, rt_args, rt_call);
}
