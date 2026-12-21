// Rattle-Metal head_output.rt SHA-256 8b1115ccd771c687da1074d3f22063ff362673aa03bf60658b357229839a891a
{
    const unsigned rt_args[] = {unsigned(greedy), unsigned(n)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return valid_input(rt0);
        case 1: return valid_head(rt0, rt1, rt2, rt3);
        case 2: invalid_head(); return 0;
        case 3: bind_head(); return 0;
        case 4: evaluate_ids(rt0, rt1, rt2, rt3); return 0;
        case 5: evaluate_scores(rt0, rt1); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_head_output, rt_args, rt_call);
}
