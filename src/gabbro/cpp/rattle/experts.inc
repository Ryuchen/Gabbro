// Rattle-Metal experts.rt SHA-256 dd1f7feffb07edcba5badeaa9ae1abc3553a492e403a03691388a038fe8bc4ba
{
    rattle::Slots<A, 17> rt_tensor;
    rattle::Slots<std::pair<A,A>, 1> rt_pair;
    rattle::Slots<std::vector<A>, 1> rt_list;
    rt_tensor.put(0, x);
    const unsigned rt_args[] = {0, unsigned(n), unsigned(target), unsigned(decode), unsigned(adapted), unsigned(offload)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_tensor.put(1, route_adapter(rt_tensor.get(rt0)));
        case 1: return rt_tensor.put(2, route_step(rt_tensor.get(rt0)));
        case 2: return rt_tensor.put(3, route_logits(rt_tensor.get(rt0)));
        case 3: return rt_tensor.put(4, fused_experts(rt_tensor.get(rt0), rt_tensor.get(rt1)));
        case 4: return rt_tensor.put(5, dense_input(rt_tensor.get(rt0)));
        case 5: return rt_tensor.put(6, fused_experts(rt_tensor.get(rt0), rt_tensor.get(rt1)));
        case 6: return rt_pair.put(0, top_experts(rt_tensor.get(rt0)));
        case 7: return rt_list.put(0, routed_experts(rt_tensor.get(rt0), rt_pair.get(rt1)));
        case 8: return rt_tensor.put(7, shared_ane(rt_tensor.get(rt0), rt_list.get(rt1), rt2));
        case 9: return rt_tensor.put(8, shared_down(rt_tensor.get(rt0)));
        case 10: return rt_tensor.put(9, shared_gate(rt_tensor.get(rt0)));
        case 11: return rt_tensor.put(10, combine_experts(rt_list.get(rt0), rt_tensor.get(rt1), rt_tensor.get(rt2)));
        case 12: return rt_tensor.put(11, gate_projection(rt_tensor.get(rt0)));
        case 13: return rt_tensor.put(12, up_projection(rt_tensor.get(rt0)));
        case 14: return rt_tensor.put(13, shared_activation(rt_tensor.get(rt0), rt_tensor.get(rt1)));
        case 15: return rt_tensor.put(14, shared_down(rt_tensor.get(rt0)));
        case 16: return rt_tensor.put(15, shared_gate(rt_tensor.get(rt0)));
        case 17: return rt_tensor.put(16, combine_experts(rt_list.get(rt0), rt_tensor.get(rt1), rt_tensor.get(rt2)));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_experts, rt_args, rt_call)));
}
