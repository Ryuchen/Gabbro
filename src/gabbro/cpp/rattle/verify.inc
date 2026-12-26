// Rattle-Metal verify.rt SHA-256 4cbea7046ff1e6a14290b2c855fee20965ce143ee206051812e5299b2ddbde40
{
    const unsigned rt_args[] = {unsigned(width), unsigned(consumed), unsigned(drawn)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return token(rt0);
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_verify, rt_args, rt_call);
}
