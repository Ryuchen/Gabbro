// Rattle-Metal tensor_import.rt SHA-256 2802a5ba286b11aea7c5be54f95db750410d67795c2f192c5cb035408f45aef1
{
    const unsigned rt_args[] = {unsigned(single), unsigned(half), unsigned(source_size), unsigned(target_size)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t rt1, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return elements();
        case 1: return read_float();
        case 2: store_half(rt0, unsigned(rt1)); return 0;
        case 3: invalid_width(); return 0;
        case 4: copy_bytes(rt0); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_tensor_import, rt_args, rt_call);
}
