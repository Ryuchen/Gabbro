// Rattle-Metal ple.rt SHA-256 2fc47ac732fa94bb95a9dd5aa1e48957223c103ebf0240344d88eee73515d07d
{
    rattle::Slots<A, 7> rt_tensor;
    rattle::Slots<std::vector<A>, 1> rt_list;
    rt_tensor.put(0, h);
    rt_tensor.put(1, emb);
    rt_tensor.put(2, prefix);
    const unsigned rt_args[] = {0, 1, 2, unsigned(n), unsigned(verify)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_tensor.put(3, key_projection(rt_tensor.get(rt0)));
        case 1: return rt_tensor.put(4, value_projection(rt_tensor.get(rt0)));
        case 2: return rt_tensor.put(5, gate(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_tensor.get(rt2)));
        case 3: return rt_list.put(0, temporal(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_tensor.get(rt2)));
        case 4: checkpoint(rt_list.get(rt0)); return 0;
        case 5: save_window(rt_list.get(rt0), rt1, rt2); return 0;
        case 6: save_window(rt_list.get(rt0), rt1, rt2); return 0;
        case 7: return rt_tensor.put(6, output(rt_list.get(rt0)));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_ple, rt_args, rt_call)));
}
