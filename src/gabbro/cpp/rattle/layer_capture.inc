// Rattle-Metal layer_capture.rt SHA-256 cbf31752311657a4bebe77ac5c37c01eaae47b00b638fbeab0f7c0b86bf22338
{
    const unsigned rt_args[] = {unsigned(recurrent)};
    auto rt_call = [&](unsigned rt_op, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: bind_conv(); return 0;
        case 1: bind_state(); return 0;
        case 2: bind_checkpoints(); return 0;
        case 3: record_body(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_layer_capture, rt_args, rt_call);
}
