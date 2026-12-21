// Rattle-Metal sample_mass.rt SHA-256 ae89f1e2fe718b16247a23e60c31470aecf9613a801b3c4772c1f6243a848e5d
{
    const unsigned rt_args[] = {unsigned(count), unsigned(trim)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t rt1, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return std::bit_cast<uint64_t>(double(ranked_score(unsigned(rt0))));
        case 1: return std::bit_cast<uint64_t>(double(ranked_score(unsigned(rt0))));
        case 2: return std::bit_cast<uint64_t>(double(round_score(std::bit_cast<double>(rt0))));
        case 3: return std::bit_cast<uint64_t>(double(temperature_scale()));
        case 4: return std::bit_cast<uint64_t>(double(exponential(std::bit_cast<double>(rt0))));
        case 5: store_probability(unsigned(rt0), std::bit_cast<double>(rt1)); return 0;
        case 6: return std::bit_cast<uint64_t>(double(probability(unsigned(rt0))));
        case 7: return std::bit_cast<uint64_t>(double(minimum_mass()));
        case 8: return std::bit_cast<uint64_t>(double(probability(unsigned(rt0))));
        case 9: return std::bit_cast<uint64_t>(double(nucleus()));
        case 10: return std::bit_cast<uint64_t>(double(probability(unsigned(rt0))));
        case 11: return std::bit_cast<uint64_t>(double(probability(unsigned(rt0))));
        case 12: store_probability(unsigned(rt0), std::bit_cast<double>(rt1)); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_sample_mass, rt_args, rt_call);
}
