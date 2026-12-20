// Rattle-Metal adaptive_depth.rt SHA-256 dd2d188af5fe1ea2d22ea276b929d4180fc23a0cf6abfdf5f3b8c9c9440ed821
{
    const unsigned rt_args[] = {unsigned(maximum), unsigned(rounds)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return faster(rt0);
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_adaptive_depth, rt_args, rt_call);
}
