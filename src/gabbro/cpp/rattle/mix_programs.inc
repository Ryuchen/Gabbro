// Rattle-Metal mix_programs.rt SHA-256 cbc0ada4239d1c66908cb362f56fef19e6f200579d6fbde4a8ac1c033a444289
{
    const unsigned rt_args[] = {unsigned(head), unsigned(limit)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: down_projection(rt0, rt1); return 0;
        case 1: up_projection(rt0); return 0;
        case 2: project_tokens(rt0, rt1); return 0;
        case 3: save_scores(rt0, rt1, rt2, rt3); return 0;
        case 4: project_tokens(rt0, rt1); return 0;
        case 5: save_head(rt0, rt1, rt2, rt3); return 0;
        case 6: save_layer(rt0, rt1, rt2); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_mix_programs, rt_args, rt_call);
}
