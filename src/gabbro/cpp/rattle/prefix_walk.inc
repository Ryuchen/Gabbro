// Rattle-Metal prefix_walk.rt SHA-256 838827c7113978109ea5175a08dcc2ffcdaf3ba7638682aee54ef2bc0744b939
{
    const unsigned rt_args[] = {unsigned(length)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return child_length(rt0);
        case 1: return matches_edge(rt0);
        case 2: return has_snapshot();
        case 3: remember_snapshot(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_prefix_walk, rt_args, rt_call);
}
