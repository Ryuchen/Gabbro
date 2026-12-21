// Rattle-Metal expert_arguments.rt SHA-256 99daf768b59e8096d1c92164fa5ef014ddc857463adb03d9e58e15951f37927c
{
    const unsigned rt_args[] = {unsigned(matrix), unsigned(gate), unsigned(rows), unsigned(width), unsigned(columns)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned rt4, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: bind_input(); return 0;
        case 1: bind_ids(); return 0;
        case 2: bind_packed(); return 0;
        case 3: bind_scales(); return 0;
        case 4: bind_biases(); return 0;
        case 5: bind_layout(rt0, rt1, rt2, rt3, rt4); return 0;
        case 6: bind_block(rt0); return 0;
        case 7: bind_block(rt0); return 0;
        case 8: bind_tokens(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_expert_arguments, rt_args, rt_call);
}
