// Rattle-Metal prepare_norm.rt SHA-256 8e25293a615831465e9a52cc0e1d8916dffa998e5f3c0d822859ed687e0d0fe3
{
    const unsigned rt_args[] = {unsigned(count)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t rt1, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return std::bit_cast<uint64_t>(double(read_norm(unsigned(rt0))));
        case 1: store_norm(unsigned(rt0), std::bit_cast<double>(rt1)); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_prepare_norm, rt_args, rt_call);
}
