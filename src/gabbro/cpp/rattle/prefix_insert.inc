// Rattle-Metal prefix_insert.rt SHA-256 a7853eccd4af8c8429b66b1772398a2245e8ed64da066ae8c07adad6ad7ee9aa
{
    const unsigned rt_args[] = {unsigned(length)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return edge_length(rt0);
        case 1: add_leaf(rt0); return 0;
        case 2: return common_length(rt0, rt1);
        case 3: split_edge(rt0); return 0;
        case 4: descend(); return 0;
        case 5: bind_snapshot(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_prefix_insert, rt_args, rt_call);
}
