// Rattle-Metal adapter_pairs.rt SHA-256 e98fac606c50817848d4e6f5219569f5f257dac35ec972d777fdf2f8d3e7f7b4
{
    const unsigned rt_args[] = {unsigned(count)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return is_left();
        case 1: return read_pair();
        case 2: missing_pair(); return 0;
        case 3: return base_prefix();
        case 4: strip_base(); return 0;
        case 5: return model_prefix();
        case 6: qualify(); return 0;
        case 7: return known_weight();
        case 8: return embedding();
        case 9: return draft();
        case 10: return routed();
        case 11: invalid_target(); return 0;
        case 12: return dimensions(rt0);
        case 13: invalid_rank(); return 0;
        case 14: return quantized();
        case 15: bind_pair(rt0); return 0;
        case 16: advance(); return 0;
        case 17: return pair_count();
        case 18: incomplete(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_adapter_pairs, rt_args, rt_call);
}
