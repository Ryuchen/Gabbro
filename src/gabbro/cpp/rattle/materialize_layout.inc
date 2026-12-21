// Rattle-Metal materialize_layout.rt SHA-256 bc43940f1c2fc1914fa5df16cb4a0a4881a5322717b33986e4d4b4dfa06c6ef8
{
    const unsigned rt_args[] = {unsigned(rank), unsigned(same), unsigned(half_input), unsigned(empty)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: conversion(rt0); return 0;
        case 1: append_axis(rt0); return 0;
        case 2: copy_grid(rt0, rt1, rt2, rt3); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_materialize_layout, rt_args, rt_call);
}
