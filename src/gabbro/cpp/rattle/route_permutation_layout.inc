// Rattle-Metal route_permutation_layout.rt SHA-256 4a0dc90a9ce7d183fe26c8c4dcd49c6a7798de6bf9817d68848968127c3ff7d5
{
    rattle::Slots<std::vector<A>, 2> rt_list;
    const unsigned rt_args[] = {unsigned(n), unsigned(grouped)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_list.put(0, block_order(rt0, rt1));
        case 1: return rt_list.put(1, row_order());
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_list.get(rattle::run(rattle::rattle_route_permutation_layout, rt_args, rt_call)));
}
