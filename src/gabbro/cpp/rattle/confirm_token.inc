// Rattle-Metal confirm_token.rt SHA-256 788ed58709855a0c166da27841cd97cdf169d9f0adfaa37c4c6a5c46dcc83fd4
{
    const unsigned rt_args[] = {unsigned(id), unsigned(limited), unsigned(adjusted)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: clear_budget(); return 0;
        case 1: consume_budget(); return 0;
        case 2: count_token(rt0); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_confirm_token, rt_args, rt_call);
}
