// Rattle-Metal readout_layout.rt SHA-256 13d48e82c15e42e7c8854f1a08239b7f78279945f947005bfa26f3e34a2d1b57
{
    const unsigned rt_args[] = {unsigned(n), unsigned(draft)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return valid_logits(rt0);
        case 1: invalid_logits(); return 0;
        case 2: signed_ids(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_readout_layout, rt_args, rt_call);
}
