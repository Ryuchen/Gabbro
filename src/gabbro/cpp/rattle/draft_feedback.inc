// Rattle-Metal draft_feedback.rt SHA-256 ae6acf2073b9c973b2c4ffe540c0933e22486e4792a5e44578a8157313f0d133
{
    const unsigned rt_args[] = {unsigned(keep), unsigned(proposed), unsigned(cost)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: cost_sample(rt0); return 0;
        case 1: depth_sample(rt0); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_draft_feedback, rt_args, rt_call);
}
