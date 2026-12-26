// Rattle-Metal ple_temporal_layout.rt SHA-256 221e52174108ae440154c3d6206538f4b57c0178ec662360e5ea3d6eb15883f9
{
    rattle::Slots<std::vector<A>, 2> rt_list;
    const unsigned rt_args[] = {unsigned(n), unsigned(verify)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: normalize(rt0); return 0;
        case 1: materialize_norm(); return 0;
        case 2: temporal(rt0); return 0;
        case 3: return rt_list.put(0, prompt_window(rt0, rt1));
        case 4: return cached(rt0);
        case 5: normalize(rt0); return 0;
        case 6: temporal(rt0); return 0;
        case 7: save_window(rt0); return 0;
        case 8: return rt_list.put(1, decode_window_result(rt0, rt1, rt2));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_list.get(rattle::run(rattle::rattle_ple_temporal_layout, rt_args, rt_call)));
}
