// Rattle-Metal readout_layout.rt SHA-256 4191b1a068c5362d90e7f3263c2e42e56889b1a63592dcf01eff7d773305c10c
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
