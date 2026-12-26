// Rattle-Metal prefix_candidates.rt SHA-256 b1679e3c8051595a740c4c1e5141e3124da422f6ba3bff4f1b742e84a2cafcc5
{
    const unsigned rt_args[] = {unsigned(length), unsigned(after)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return try_checkpoint(rt0);
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_prefix_candidates, rt_args, rt_call);
}
