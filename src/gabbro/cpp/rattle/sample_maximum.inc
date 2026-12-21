// Rattle-Metal sample_maximum.rt SHA-256 ff5318ad24e9d312fce8e85edcc7a906b3f328c64863d926cced3efcf45174eb
{
    const unsigned rt_args[] = {unsigned(width)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return std::bit_cast<uint64_t>(double(logit(unsigned(rt0))));
        case 1: return std::bit_cast<uint64_t>(double(logit(unsigned(rt0))));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_sample_maximum, rt_args, rt_call);
}
