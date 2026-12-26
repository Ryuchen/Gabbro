// Rattle-Metal weight_schedule.rt SHA-256 7b6f7e17c199b0180a84686d37e2f2da8bf8e0ff94bb4d8b9906b97ded6245f0
{
    const unsigned rt_args[] = {unsigned(depth)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned rt4, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: prepare_layer(rt0, rt1); return 0;
        case 1: prepare_layer(rt0, rt1); return 0;
        case 2: check_mixer(rt0); return 0;
        case 3: check_mixer(rt0); return 0;
        case 4: check_head(rt0, rt1, rt2); return 0;
        case 5: check_hidden(rt0, rt1); return 0;
        case 6: check_embedding(rt0, rt1); return 0;
        case 7: check_attention(rt0, rt1, rt2); return 0;
        case 8: check_attention(rt0, rt1, rt2); return 0;
        case 9: check_attention(rt0, rt1, rt2); return 0;
        case 10: check_attention(rt0, rt1, rt2); return 0;
        case 11: check_attention(rt0, rt1, rt2); return 0;
        case 12: check_norms(rt0, rt1); return 0;
        case 13: prepare_hc(rt0, rt1, rt2, rt3, rt4); return 0;
        case 14: prepare_hc(rt0, rt1, rt2, rt3, rt4); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_weight_schedule, rt_args, rt_call);
}
