// Rattle-Metal tiled_product.rt SHA-256 54f09d843ec7731f7bbb0f63a6a7aceca832b0814f44af17caf4bc84465dd21b
{
    const unsigned rt_args[] = {unsigned(m), unsigned(n), unsigned(k), unsigned(bits), unsigned(parts)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t rt1, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: product(unsigned(rt0), unsigned(rt1)); return 0;
        case 1: direct_result(); return 0;
        case 2: reduce_parts(unsigned(rt0), rt1); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_tiled_product, rt_args, rt_call);
}
