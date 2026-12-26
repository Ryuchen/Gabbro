// Rattle-Metal chunk_residual.rt SHA-256 4ec8bbd43300a6354ed4644ff6221a51026e448fef06ff9d0b7bb6a7c034bdc4
{
    const unsigned rt_args[] = {unsigned(count)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return write_chunk(rt0, rt1);
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_chunk_residual, rt_args, rt_call);
}
