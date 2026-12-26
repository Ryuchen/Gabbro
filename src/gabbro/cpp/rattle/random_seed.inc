// Rattle-Metal random_seed.rt SHA-256 216b6026e7fe0b40c113b7ac7ee825010b7341a3553b4384acddf625ab781920
{
    const unsigned rt_args[] = {unsigned(seed), unsigned(count)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: put_word(rt0, rt1); return 0;
        case 1: put_word(rt0, rt1); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_random_seed, rt_args, rt_call);
}
