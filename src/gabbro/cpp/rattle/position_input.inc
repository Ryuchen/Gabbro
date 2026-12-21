// Rattle-Metal position_input.rt SHA-256 882880b9a40f8d560b706e3471c2deb0ea148b45699bbbef81ea45333715ab39
{
    rattle::Slots<A, 2> rt_tensor;
    const unsigned rt_args[] = {unsigned(positioned)};
    auto rt_call = [&](unsigned rt_op, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_tensor.put(0, position_tensor());
        case 1: return rt_tensor.put(1, scalar_position());
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_position_input, rt_args, rt_call)));
}
