// Rattle-Metal projection_input.rt SHA-256 989a400c419b0def4b0f98cb169357386e2fafa07a2543199b4b662feee6601b
{
    const unsigned rt_args[] = {unsigned(half_input), unsigned(contiguous), unsigned(half_scale), unsigned(decode)};
    auto rt_call = [&](unsigned rt_op, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return dimensions();
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_projection_input, rt_args, rt_call);
}
