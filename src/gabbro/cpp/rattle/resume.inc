// Rattle-Metal resume.rt SHA-256 7158e6b4ffdb33e8ee0d1bbc0258b8c974578ceb6be4004fc6b996cb966d25cd
{
    const unsigned rt_args[] = {unsigned(size), unsigned(cached), unsigned(draft)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: draft_range(rt0, rt1); return 0;
        case 1: draft_range(rt0, rt1); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_resume, rt_args, rt_call);
}
