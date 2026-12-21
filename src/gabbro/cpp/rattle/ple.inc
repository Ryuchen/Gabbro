// Rattle-Metal ple.rt SHA-256 3f952927ba1e4de2159548a5c0e85784ce9a20bcfb2f14b7b6f51033f7e94067
{
    rattle::Slots<A, 10> rt_tensor;
    rattle::Slots<std::vector<A>, 1> rt_list;
    rt_tensor.put(0, h);
    rt_tensor.put(1, emb);
    const unsigned rt_args[] = {0, 1, unsigned(present), unsigned(n), unsigned(verify), unsigned(planned)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_tensor.put(2, cached_prefix());
        case 1: return rt_tensor.put(3, empty_prefix(rt0, rt1));
        case 2: return rt_tensor.put(4, key_step(rt_tensor.get(rt0)));
        case 3: return rt_tensor.put(5, value_step(rt_tensor.get(rt0)));
        case 4: return rt_tensor.put(6, key_projection(rt_tensor.get(rt0)));
        case 5: return rt_tensor.put(7, value_projection(rt_tensor.get(rt0)));
        case 6: return rt_tensor.put(8, gate(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_tensor.get(rt2)));
        case 7: return rt_list.put(0, temporal(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_tensor.get(rt2)));
        case 8: checkpoint(rt_list.get(rt0), rt1); return 0;
        case 9: save_window(rt_list.get(rt0), rt1, rt2, rt3); return 0;
        case 10: save_prefix(rt_list.get(rt0), rt1); return 0;
        case 11: return rt_tensor.put(9, output(rt_list.get(rt0), rt1));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_ple, rt_args, rt_call)));
}
