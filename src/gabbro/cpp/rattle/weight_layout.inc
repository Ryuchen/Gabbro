// Rattle-Metal weight_layout.rt SHA-256 67ae9460b11d3578d4e61414a70e96d4e87c89791d0a764224102bcd19bb87cf
{
    const unsigned rt_args[] = {unsigned(draft), unsigned(gdn8), unsigned(routed)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned rt4, unsigned rt5) -> unsigned {
        switch (rt_op) {
        case 0: return prepare_block();
        case 1: pack_gdn(rt0, rt1, rt2, rt3); return 0;
        case 2: check_router(rt0, rt1); return 0;
        case 3: check_projection(rt0, rt1, rt2, rt3, rt4, rt5); return 0;
        case 4: check_projection(rt0, rt1, rt2, rt3, rt4, rt5); return 0;
        case 5: check_projection(rt0, rt1, rt2, rt3, rt4, rt5); return 0;
        case 6: check_projection(rt0, rt1, rt2, rt3, rt4, rt5); return 0;
        case 7: check_projection(rt0, rt1, rt2, rt3, rt4, rt5); return 0;
        case 8: check_projection(rt0, rt1, rt2, rt3, rt4, rt5); return 0;
        case 9: check_projection(rt0, rt1, rt2, rt3, rt4, rt5); return 0;
        case 10: pack_experts(rt0, rt1); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_weight_layout, rt_args, rt_call);
}
