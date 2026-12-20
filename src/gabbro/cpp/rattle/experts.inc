// Rattle-Metal experts.rt SHA-256 4bb6e7154f0a0e4765f2d743751beb57a260e9ba30607a393bfa450d5cfb0e84
{
    rattle::Slots<A, 11> rt_tensor;
    rattle::Slots<std::pair<A,A>, 1> rt_pair;
    rattle::Slots<std::vector<A>, 1> rt_list;
    rt_tensor.put(0, x);
    const unsigned rt_args[] = {0, unsigned(n), unsigned(target), unsigned(planned), unsigned(offload)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_tensor.put(1, route_logits(rt_tensor.get(rt0), rt1));
        case 1: return rt_tensor.put(2, fused_experts(rt_tensor.get(rt0), rt_tensor.get(rt1), rt2));
        case 2: return rt_pair.put(0, top_experts(rt_tensor.get(rt0)));
        case 3: return rt_list.put(0, routed_experts(rt_tensor.get(rt0), rt_pair.get(rt1)));
        case 4: return rt_tensor.put(3, shared_ane(rt_tensor.get(rt0), rt_list.get(rt1)));
        case 5: return rt_tensor.put(4, shared_down(rt_tensor.get(rt0)));
        case 6: return rt_tensor.put(5, shared_gate(rt_tensor.get(rt0)));
        case 7: return rt_tensor.put(6, combine_experts(rt_list.get(rt0), rt_tensor.get(rt1), rt_tensor.get(rt2)));
        case 8: return rt_tensor.put(7, shared_gpu(rt_tensor.get(rt0)));
        case 9: return rt_tensor.put(8, shared_down(rt_tensor.get(rt0)));
        case 10: return rt_tensor.put(9, shared_gate(rt_tensor.get(rt0)));
        case 11: return rt_tensor.put(10, combine_experts(rt_list.get(rt0), rt_tensor.get(rt1), rt_tensor.get(rt2)));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_experts, rt_args, rt_call)));
}
