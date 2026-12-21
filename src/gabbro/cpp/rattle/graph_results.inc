// Rattle-Metal graph_results.rt SHA-256 976c8c194ac09f57e112814666c8d24bd512b8fdbcc9d9fb52750c61212bc79c
{
    const unsigned rt_args[] = {unsigned(inputs), unsigned(outputs), unsigned(count), unsigned(computed_count)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: export_all(); return 0;
        case 1: return result_slot(unsigned(rt0));
        case 2: export_constant(unsigned(rt0)); return 0;
        case 3: export_input(unsigned(rt0)); return 0;
        case 4: export_tensor(unsigned(rt0)); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_graph_results, rt_args, rt_call);
}
