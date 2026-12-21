// Rattle-Metal prompt_token.rt SHA-256 1757c1123f5109449f1f55678dca41787bb58809703aa117e0cbc748b21fe2a9
{
    const unsigned rt_args[] = {unsigned(height), unsigned(exhausted), unsigned(reporting)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return confirm_first(rt0);
        case 1: return sample_last(rt0, rt1);
        case 2: return confirm_first(rt0);
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_prompt_token, rt_args, rt_call);
}
