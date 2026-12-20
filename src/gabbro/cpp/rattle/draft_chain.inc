// Rattle-Metal draft_chain.rt SHA-256 07393f20e658d368ffb1ca89eda2885eda454f33eb416383c94436c7ac5c3afc
{
    const unsigned rt_args[] = {unsigned(count), unsigned(proposed)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: publish_draft(); return 0;
        case 1: return predict_draft();
        case 2: extend_draft(rt0, rt1); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_draft_chain, rt_args, rt_call);
}
