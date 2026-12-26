// Rattle-Metal snapshot_transfer.rt SHA-256 61cc29f8e02c7dd106e08f9d23f05675f6c2d98f67262bd47e3662ac7ded2fac
{
    const unsigned rt_args[] = {unsigned(depth)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: transfer_layer(rt0); return 0;
        case 1: transfer_history(); return 0;
        case 2: transfer_draft(); return 0;
        case 3: transfer_position(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_snapshot_transfer, rt_args, rt_call);
}
