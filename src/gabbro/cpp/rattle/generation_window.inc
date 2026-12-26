// Rattle-Metal generation_window.rt SHA-256 4b588354c8e8065cc81e94c9cbb7065cd312779b5e45706b37953c9f41eb08e4
{
    const unsigned rt_args[] = {unsigned(rows), unsigned(scores)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: evaluate_scores(); return 0;
        case 1: return score_count();
        case 2: return exhausted();
        case 3: sample_row(rt0, rt1); return 0;
        case 4: replace_token(rt0, rt1); return 0;
        case 5: return confirm_row(rt0);
        case 6: return matches_draft(rt0, rt1);
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_generation_window, rt_args, rt_call);
}
