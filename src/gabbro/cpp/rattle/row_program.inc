// Rattle-Metal row_program.rt SHA-256 1464f045e626c2f10003f2f8c6d3b36e6009ba81aba2fff2948d84a55c1a36bc
{
    rattle::Slots<std::shared_ptr<Plan>, 3> rt_plan;
    const unsigned rt_args[] = {unsigned(rows), unsigned(capacity)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_plan.put(0, create());
        case 1: return available(rt0);
        case 2: return rt_plan.put(1, create());
        case 3: save(rt0, rt_plan.get(rt1)); return 0;
        case 4: return rt_plan.put(2, cached(rt0));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_plan.get(rattle::run(rattle::rattle_row_program, rt_args, rt_call)));
}
