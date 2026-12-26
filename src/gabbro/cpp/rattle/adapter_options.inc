// Rattle-Metal adapter_options.rt SHA-256 f907e29f611360efef7d3d2feaab691fe078564d3d93110cadc68934452a2a20
{
    const unsigned rt_args[] = {unsigned(has_peft), unsigned(flags), unsigned(patterns)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return has_type();
        case 1: return mlx_lora();
        case 2: invalid_type(); return 0;
        case 3: return peft_lora();
        case 4: return has_bias();
        case 5: return no_bias();
        case 6: invalid_plain(); return 0;
        case 7: return variant(rt0);
        case 8: invalid_variant(); return 0;
        case 9: return read_option(rt0);
        case 10: return empty_map();
        case 11: return empty_list();
        case 12: invalid_pattern(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_adapter_options, rt_args, rt_call);
}
