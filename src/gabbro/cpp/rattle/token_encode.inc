// Rattle-Metal token_encode.rt SHA-256 9183c9380bd7d4516c5d35526184ee69c05ab8097a896c856f057d197ffe5c94
{
    const unsigned rt_args[] = {unsigned(length)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return match_end(rt0, rt1);
        case 1: merge_piece(rt0, rt1); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_token_encode, rt_args, rt_call);
}
