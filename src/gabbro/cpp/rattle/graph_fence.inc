// Rattle-Metal graph_fence.rt SHA-256 81824e7d8f9e90adfa355aa778766428f9673ed71a0a3f7d467fe7a175fd39f0
{
    const unsigned rt_args[] = {unsigned(independent), unsigned(base), unsigned(outputs), unsigned(inputs), unsigned(workspace)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return depends_on(rt0, rt1, rt2);
        case 1: drop_fence(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_graph_fence, rt_args, rt_call);
}
