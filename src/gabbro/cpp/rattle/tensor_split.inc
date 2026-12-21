// Rattle-Metal tensor_split.rt SHA-256 4df9c13a7638095cd021feafeb4858ecbe02f094e3a8b91674fc7af777a482f1
{
    const unsigned rt_args[] = {unsigned(count), unsigned(width), unsigned(equal)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: uneven_split(); return 0;
        case 1: return cut(rt0);
        case 2: invalid_slice(); return 0;
        case 3: take_slice(rt0, rt1); return 0;
        case 4: take_slice(rt0, rt1); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_tensor_split, rt_args, rt_call);
}
