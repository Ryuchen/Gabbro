// Rattle-Metal cache_extend.rt SHA-256 753627e1d2611a630fb189f0a74bb4ccfdf00b50c7677671d31fcfa44ba5a2c6
{
    rattle::Slots<A, 3> rt_tensor;
    const unsigned rt_args[] = {unsigned(present), unsigned(offset), unsigned(length), unsigned(reserve), unsigned(positioned)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: seed(); return 0;
        case 1: return rt_tensor.put(0, full_view());
        case 2: return current();
        case 3: append(rt0); return 0;
        case 4: return rt_tensor.put(1, full_view());
        case 5: return rt_tensor.put(2, prefix_view(rt0));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_cache_extend, rt_args, rt_call)));
}
