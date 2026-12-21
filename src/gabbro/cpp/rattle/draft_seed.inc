// Rattle-Metal draft_seed.rt SHA-256 4b03c34c258296da00a484e60268cd0419a1c7f939ee0e740d0db0f72d213176
{
    const unsigned rt_args[] = {unsigned(begin), unsigned(end), unsigned(exact), unsigned(position)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: stage_tokens(rt0, rt1); return 0;
        case 1: append_current(); return 0;
        case 2: advance_draft(rt0); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_draft_seed, rt_args, rt_call);
}
