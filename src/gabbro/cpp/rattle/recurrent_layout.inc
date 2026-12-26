// Rattle-Metal recurrent_layout.rt SHA-256 8ad6a5e961f2666d475ebc9d50b5eaf1c9e8ef9da8d4e0be514a53d5e11da9cf
{
    const unsigned rt_args[] = {unsigned(rows)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned rt4, unsigned rt5) -> unsigned {
        switch (rt_op) {
        case 0: return program_slot(rt0);
        case 1: base_shapes(rt0, rt1, rt2, rt3); return 0;
        case 2: checkpoint_shapes(rt0, rt1, rt2, rt3, rt4); return 0;
        case 3: prepare_step(rt0, rt1); return 0;
        case 4: update_step(rt0); return 0;
        case 5: gate_step(rt0); return 0;
        case 6: make_plan(rt0, rt1, rt2, rt3, rt4, rt5); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_recurrent_layout, rt_args, rt_call);
}
