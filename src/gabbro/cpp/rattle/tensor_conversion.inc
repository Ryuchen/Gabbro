// Rattle-Metal tensor_conversion.rt SHA-256 f17931c4c5eb815e38e3b59b653a3c02cfcfa48e821b097ee1d3a1ed936d3568
{
    rattle::Slots<Tensor, 3> rt_view;
    const unsigned rt_args[] = {unsigned(copy), unsigned(contiguous), unsigned(same), unsigned(source), unsigned(target), unsigned(half), unsigned(single)};
    auto rt_call = [&](unsigned rt_op, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_view.put(0, original());
        case 1: return rt_view.put(1, original());
        case 2: invalid_cast(); return 0;
        case 3: return rt_view.put(2, materialize());
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_view.get(rattle::run(rattle::rattle_tensor_conversion, rt_args, rt_call)));
}
