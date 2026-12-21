// Rattle-Metal sample_adjust.rt SHA-256 5a31f73c89e5df5a7ddad6e8cf9e3bab84e7b92c5e2492de74b698d3b40a9c3b
{
    const unsigned rt_args[] = {unsigned(biases), unsigned(penalties)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: next_bias(); return 0;
        case 1: return std::bit_cast<uint64_t>(double(score()));
        case 2: return std::bit_cast<uint64_t>(double(weight()));
        case 3: store_score(std::bit_cast<double>(rt0)); return 0;
        case 4: next_penalty(); return 0;
        case 5: return std::bit_cast<uint64_t>(double(score()));
        case 6: return std::bit_cast<uint64_t>(double(repetition_scale()));
        case 7: store_score(std::bit_cast<double>(rt0)); return 0;
        case 8: return std::bit_cast<uint64_t>(double(repetition_scale()));
        case 9: store_score(std::bit_cast<double>(rt0)); return 0;
        case 10: return std::bit_cast<uint64_t>(double(presence_cost()));
        case 11: return std::bit_cast<uint64_t>(double(weight()));
        case 12: return std::bit_cast<uint64_t>(double(frequency_cost()));
        case 13: return std::bit_cast<uint64_t>(double(score()));
        case 14: store_score(std::bit_cast<double>(rt0)); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_sample_adjust, rt_args, rt_call);
}
