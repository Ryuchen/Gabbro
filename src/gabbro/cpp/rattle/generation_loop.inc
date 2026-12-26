// Rattle-Metal generation_loop.rt SHA-256 c8c49f006b765188b60926fe2d3538ba94404de274973f3da434d5a49a8e9b5b
{
    const unsigned rt_args[] = {unsigned(limit), unsigned(polling)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return generated();
        case 1: check_decode(); return 0;
        case 2: return std::bit_cast<uint64_t>(double(burst_elapsed()));
        case 3: return std::bit_cast<uint64_t>(double(burst_limit()));
        case 4: poll_request(); return 0;
        case 5: return next_round(unsigned(rt0));
        case 6: return generated();
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_generation_loop, rt_args, rt_call);
}
