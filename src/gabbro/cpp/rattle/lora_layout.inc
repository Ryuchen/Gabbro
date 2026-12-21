// Rattle-Metal lora_layout.rt SHA-256 ddd690eb2e369a6e39c6131c28290d03d944582089a5b215062e4de517430e91
{
    rattle::Slots<Dispatch, 3> rt_dispatch;
    const unsigned rt_args[] = {unsigned(m), unsigned(k), unsigned(n), unsigned(stage)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_dispatch.put(0, project_tile(rt0, rt1, rt2, rt3));
        case 1: return rt_dispatch.put(1, project_tile(rt0, rt1, rt2, rt3));
        case 2: return rt_dispatch.put(2, project_tile(rt0, rt1, rt2, rt3));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_dispatch.get(rattle::run(rattle::rattle_lora_layout, rt_args, rt_call)));
}
