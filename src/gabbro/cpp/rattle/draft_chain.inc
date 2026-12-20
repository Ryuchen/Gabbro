// Rattle-Metal draft_chain.rt SHA-256 0dcd83c10da6344ffef41efa775fe72d9979b40a1ef0ecc17d2cdd707b03ad4a
{
    const unsigned rt_args[] = {unsigned(count), unsigned(proposed)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: publish_draft(); return 0;
        case 1: queue_draft(rt0); return 0;
        case 2: evaluate_drafts(); return 0;
        case 3: return read_draft(rt0);
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_draft_chain, rt_args, rt_call);
}
