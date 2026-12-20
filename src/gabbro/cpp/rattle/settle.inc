// Rattle-Metal settle.rt SHA-256 d8065b54bb2902264bddfcdb30df41867654176615628e3b8951ab8386da894a
{
    const unsigned rt_args[] = {unsigned(end), unsigned(width), unsigned(keep), unsigned(first)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: position(rt0, rt1); return 0;
        case 1: return token(rt0);
        case 2: return token(rt0);
        case 3: history(rt0, rt1); return 0;
        case 4: rollback(rt0, rt1); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_settle, rt_args, rt_call);
}
