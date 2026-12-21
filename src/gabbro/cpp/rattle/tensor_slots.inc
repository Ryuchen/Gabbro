// Rattle-Metal tensor_slots.rt SHA-256 67339d319e6ed2823fa514c525f4533cb6bf81645039ca442391a666221940ad
{
    const unsigned rt_args[] = {unsigned(count)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: append_slot(rt0); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_tensor_slots, rt_args, rt_call);
}
