// Rattle-Metal ane_limit.rt SHA-256 8242e580aab8955f5da23c500ca1c94f69d74bd21a92dfded286446f792db249
{
    const unsigned rt_args[] = {unsigned(count), unsigned(width)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return std::bit_cast<uint64_t>(double(weight_at(unsigned(rt0))));
        case 1: set_limit(std::bit_cast<double>(rt0)); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_ane_limit, rt_args, rt_call);
}
