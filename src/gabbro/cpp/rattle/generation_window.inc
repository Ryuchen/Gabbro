// Rattle-Metal generation_window.rt SHA-256 5072b701c1395a6e2c50fb6afce4b3b327064b2072e390cb530a5c2e9231bc3f
{
    const unsigned rt_args[] = {unsigned(rows), unsigned(scores)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return exhausted();
        case 1: sample_row(rt0); return 0;
        case 2: replace_token(rt0, rt1); return 0;
        case 3: return confirm_row(rt0);
        case 4: return matches_draft(rt0, rt1);
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_generation_window, rt_args, rt_call);
}
