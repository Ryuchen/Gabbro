// Rattle-Metal layer_checkpoints.rt SHA-256 f8081a8cef12144abf5db6f927088ed0f1608b8615a4aac657802e3c3452b502
{
    const unsigned rt_args[] = {unsigned(rows), unsigned(present)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned rt4, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: append_window(rt0); return 0;
        case 1: append_window(rt0); return 0;
        case 2: start_history(); return 0;
        case 3: recover(rt0, rt1, rt2, rt3, rt4); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_layer_checkpoints, rt_args, rt_call);
}
