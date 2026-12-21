// Rattle-Metal sample_logits.rt SHA-256 b56176427c0e7815b1e350d047c4ea29b2c809d8bf5d9400308e9d0d4d6cefe6
{
    const unsigned rt_args[] = {unsigned(mode)};
    auto rt_call = [&](unsigned rt_op, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return best_token();
        case 1: return sample_values();
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_sample_logits, rt_args, rt_call);
}
