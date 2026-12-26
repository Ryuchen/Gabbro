// Rattle-Metal adapter_storage.rt SHA-256 550b6902d557e868d8c1729068125565b79796f454ba854eaeda833521e9bd4e
{
    const unsigned rt_args[] = {unsigned(scaled), unsigned(transpose)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: transpose_shape(rt0, rt1); return 0;
        case 1: float_output(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_adapter_storage, rt_args, rt_call);
}
