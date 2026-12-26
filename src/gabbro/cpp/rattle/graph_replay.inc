// Rattle-Metal graph_replay.rt SHA-256 b884f18defb048e233a45c4da0a96e9ebdb582acff80b479eba6af84914b6254
{
    const unsigned rt_args[] = {unsigned(nodes), unsigned(outputs), unsigned(lowered), unsigned(provided), unsigned(expected), unsigned(count)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t rt1, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: invalid_arity(); return 0;
        case 1: return matches(unsigned(rt0));
        case 2: invalid_tensor(); return 0;
        case 3: bind_arguments(); return 0;
        case 4: bind_constants(); return 0;
        case 5: return output_count(unsigned(rt0));
        case 6: run_single(unsigned(rt0), unsigned(rt1)); return 0;
        case 7: run_many(unsigned(rt0)); return 0;
        case 8: export_results(); return 0;
        case 9: begin_replay(); return 0;
        case 10: return begin_node(unsigned(rt0));
        case 11: return consumes(unsigned(rt0), unsigned(rt1));
        case 12: take_input(unsigned(rt0), unsigned(rt1)); return 0;
        case 13: return input_slot(unsigned(rt0), unsigned(rt1));
        case 14: copy_tensor(unsigned(rt0), unsigned(rt1)); return 0;
        case 15: copy_constant(unsigned(rt0), unsigned(rt1)); return 0;
        case 16: return output_count(unsigned(rt0));
        case 17: run_single(unsigned(rt0), unsigned(rt1)); return 0;
        case 18: run_many(unsigned(rt0)); return 0;
        case 19: return result_slot(unsigned(rt0));
        case 20: copy_tensor(unsigned(rt0), unsigned(rt1)); return 0;
        case 21: copy_constant(unsigned(rt0), unsigned(rt1)); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_graph_replay, rt_args, rt_call);
}
