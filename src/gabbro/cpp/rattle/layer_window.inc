// Rattle-Metal layer_window.rt SHA-256 0f4fc52cfe5fe43a6b512b5218c457c772c130d417d551c4caa8aa9c1a8083d5
{
    const unsigned rt_args[] = {unsigned(rows), unsigned(offset), unsigned(decode), unsigned(linear), unsigned(adapted)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: select_window(rt0, rt1, rt2, rt3); return 0;
        case 1: select_window(rt0, rt1, rt2, rt3); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_layer_window, rt_args, rt_call);
}
