// Rattle-Metal token_ids.rt SHA-256 edbd6da385f16f6c842db791f1d63bf3c803be4429cc57daa9cbf434bb7ed28e
{
    const unsigned rt_args[] = {unsigned(count)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return read_id(rt0);
        case 1: invalid_id(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_token_ids, rt_args, rt_call);
}
