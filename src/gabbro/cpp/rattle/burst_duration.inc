// Rattle-Metal burst_duration.rt SHA-256 6d698bd35a958a96fd821d705eb5b124e7183d8e7b871b3e9552c2b99935ee02
{
    const unsigned rt_args[] = {unsigned(modes)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return matches(unsigned(rt0));
        case 1: set_duration(std::bit_cast<double>(rt0)); return 0;
        case 2: set_duration(std::bit_cast<double>(rt0)); return 0;
        case 3: set_duration(std::bit_cast<double>(rt0)); return 0;
        case 4: set_duration(std::bit_cast<double>(rt0)); return 0;
        case 5: invalid_mode(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_burst_duration, rt_args, rt_call);
}
