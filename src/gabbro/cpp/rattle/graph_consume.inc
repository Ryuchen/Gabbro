// Rattle-Metal graph_consume.rt SHA-256 bc114bbf21d4db49d9d31c669316a93326f633547f6daf97f0aa0fd504bd9b9c
{
    const unsigned rt_args[] = {unsigned(nodes), unsigned(slots)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return input_count(rt0);
        case 1: return read_slot(rt0, rt1);
        case 2: return last_read(rt0);
        case 3: consume(rt0, rt1, rt2); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_graph_consume, rt_args, rt_call);
}
