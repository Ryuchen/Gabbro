// Rattle-Metal ane_batches.rt SHA-256 192d40dea171c8bc5369fef3f6fc10d76dcfc93140fcf0b79fc486ae2d88cf74
{
    const unsigned rt_args[] = {unsigned(rows), unsigned(width), unsigned(slots)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: run_batch(rt0); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_ane_batches, rt_args, rt_call);
}
