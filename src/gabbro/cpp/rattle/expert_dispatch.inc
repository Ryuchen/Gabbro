// Rattle-Metal expert_dispatch.rt SHA-256 2f37eb1dfa564d88d5cefc50c20f4b7380f70c311e523d9db0cf9fdbb0d0d125
{
    rattle::Slots<std::shared_ptr<Plan>, 2> rt_plan;
    const unsigned rt_args[] = {unsigned(rows), unsigned(residual), unsigned(bits)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return has_plan(rt0, rt1, rt2);
        case 1: return rt_plan.put(0, cached_plan());
        case 2: prepare_kernels(rt0); return 0;
        case 3: select_routes(rt0); return 0;
        case 4: evaluate_gate(rt0); return 0;
        case 5: evaluate_down(rt0, rt1); return 0;
        case 6: return rt_plan.put(1, expert_plan(rt0, rt1, rt2));
        case 7: save_plan(rt_plan.get(rt0)); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_plan.get(rattle::run(rattle::rattle_expert_dispatch, rt_args, rt_call)));
}
