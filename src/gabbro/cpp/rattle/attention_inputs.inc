// Rattle-Metal attention_inputs.rt SHA-256 e7d31a5fb9852170eff5014e04bc22ff8524726cd213ed7b21a4880d8e3cd9fd
{
    const unsigned rt_args[] = {unsigned(len), unsigned(masked)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return cached(rt0);
        case 1: prepare(rt0); return 0;
        case 2: bind_query(); return 0;
        case 3: bind_keys(); return 0;
        case 4: bind_values(); return 0;
        case 5: bind_start(); return 0;
        case 6: bind_mask(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_attention_inputs, rt_args, rt_call);
}
