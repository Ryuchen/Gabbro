// Rattle-Metal draft_refresh.rt SHA-256 4c330d743ade0e2b71d7f8d656ad243aeee13c79c3ab755dec5a807b693b3b90
{
    const unsigned rt_args[] = {unsigned(credit), unsigned(emitted), unsigned(tried), unsigned(adapted), unsigned(target)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: set_credit(rt0); return 0;
        case 1: return in_shortlist(rt0);
        case 2: invalidate(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_draft_refresh, rt_args, rt_call);
}
