// Rattle-Metal encode_plan.rt SHA-256 9e0cf8496bc76b7dc6dbd0734823b6eda02fb1b258f047efa898ca991dd83861
{
    const unsigned rt_args[] = {unsigned(output_count), unsigned(step_count), unsigned(scratch)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: prepare_output(rt0); return 0;
        case 1: return begin_step(rt0);
        case 2: return binding_source(rt0);
        case 3: bind_input(rt0); return 0;
        case 4: bind_output(rt0); return 0;
        case 5: bind_scratch(rt0); return 0;
        case 6: return dispatch_step();
        case 7: scratch_barrier(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_encode_plan, rt_args, rt_call);
}
