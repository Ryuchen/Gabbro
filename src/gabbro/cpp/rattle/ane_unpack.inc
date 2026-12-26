// Rattle-Metal ane_unpack.rt SHA-256 511aca8d5b27bb715e9a2d7d20b979d6d8d678b61b9556f012c17a24ce90622d
{
    const unsigned rt_args[] = {unsigned(group), unsigned(bits)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t rt1, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return packed_bytes();
        case 1: allocate_weights(unsigned(rt0)); return 0;
        case 2: return std::bit_cast<uint64_t>(double(group_scale(unsigned(rt0))));
        case 3: return std::bit_cast<uint64_t>(double(group_bias(unsigned(rt0))));
        case 4: return byte_at(unsigned(rt0));
        case 5: store_weight(unsigned(rt0), unsigned(rt1)); return 0;
        case 6: store_weight(unsigned(rt0), unsigned(rt1)); return 0;
        case 7: return byte_at(unsigned(rt0));
        case 8: store_weight(unsigned(rt0), unsigned(rt1)); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_ane_unpack, rt_args, rt_call);
}
