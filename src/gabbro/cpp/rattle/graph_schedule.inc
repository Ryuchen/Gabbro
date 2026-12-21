// Rattle-Metal graph_schedule.rt SHA-256 24c2fe4aa5d4e110499343cf309d87cfd8e70633bdbb841757ee5c91f4009251
{
    const unsigned rt_args[] = {unsigned(nodes), unsigned(slots), unsigned(outputs), unsigned(inputs)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t rt1, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return input_count(unsigned(rt0));
        case 1: return read_slot(unsigned(rt0), unsigned(rt1));
        case 2: set_last(unsigned(rt0), unsigned(rt1)); return 0;
        case 3: return result_id(unsigned(rt0));
        case 4: set_last(unsigned(rt0), unsigned(rt1)); return 0;
        case 5: return export_index(unsigned(rt0));
        case 6: mark_result(unsigned(rt0), unsigned(rt1)); return 0;
        case 7: return lower_graph();
        case 8: plan_consumption(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_graph_schedule, rt_args, rt_call);
}
