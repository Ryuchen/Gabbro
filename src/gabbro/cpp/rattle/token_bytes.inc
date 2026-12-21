// Rattle-Metal token_bytes.rt SHA-256 82981f9a12cda332529775dd31b2a69a12c9420f36742ed0ef29f1a4256e6ca0
{
    const unsigned rt_args[] = {unsigned(length)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return encoded_byte(rt0);
        case 1: invalid_base64(); return 0;
        case 2: append_byte(rt0); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_token_bytes, rt_args, rt_call);
}
