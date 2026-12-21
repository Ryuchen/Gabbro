// Rattle-Metal attention_rotation.rt SHA-256 720c5e08500b1f93df727f849f384362310bb4d1c5ae48bdadd6c6aa031f7039
{
    rattle::Slots<A, 2> rt_tensor;
    const unsigned rt_args[] = {unsigned(positioned)};
    auto rt_call = [&](unsigned rt_op, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_tensor.put(0, rotate_view());
        case 1: return rt_tensor.put(1, rotate_contiguous());
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_attention_rotation, rt_args, rt_call)));
}
