// Rattle-Metal rejection_mass.rt SHA-256 b3c5b7ab876b24c071cd21fdafaf9d7ad0b68f57b9c16d1ed137916fd0502ff8
{
    const unsigned rt_args[] = {unsigned(n), unsigned(proposed)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t rt1, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return candidate(unsigned(rt0));
        case 1: return std::bit_cast<uint64_t>(double(proposal_probability(unsigned(rt0))));
        case 2: return std::bit_cast<uint64_t>(double(cumulative(unsigned(rt0))));
        case 3: accept_proposal(); return 0;
        case 4: store_mass(unsigned(rt0), std::bit_cast<double>(rt1)); return 0;
        case 5: accept_proposal(); return 0;
        case 6: return candidate(unsigned(rt0));
        case 7: return std::bit_cast<uint64_t>(double(cumulative(unsigned(rt0))));
        case 8: store_mass(unsigned(rt0), std::bit_cast<double>(rt1)); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_rejection_mass, rt_args, rt_call);
}
