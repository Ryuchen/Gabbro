// Rattle-Metal bpe_order.rt SHA-256 7cc50ef7d448d98694671d00106446b7d5e75fe156ec586e90395591a3d7f811
{
    const unsigned rt_args[] = {unsigned(a), unsigned(b)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return field(rt0, rt1);
        case 1: return field(rt0, rt1);
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_bpe_order, rt_args, rt_call);
}
