// Rattle-Metal projections.rt SHA-256 99b9d522dd3a65de30880db79b989f1e46db8a6aacf1ff9147cade4759e5b6fe
{
    rattle::Slots<A, 9> rt_tensor;
    rattle::Slots<std::array<A,4>, 3> rt_projections;
    rt_tensor.put(0, x);
    const unsigned rt_args[] = {0, unsigned(linear), unsigned(planned), unsigned(width), unsigned(eight_bit)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_projections.put(0, packed_inputs(rt_tensor.get(rt0)));
        case 1: return rt_tensor.put(1, project_qkv(rt_tensor.get(rt0)));
        case 2: return rt_tensor.put(2, project_z(rt_tensor.get(rt0)));
        case 3: return rt_tensor.put(3, project_a(rt_tensor.get(rt0)));
        case 4: return rt_tensor.put(4, project_b(rt_tensor.get(rt0)));
        case 5: return rt_projections.put(1, bundle(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_tensor.get(rt2), rt_tensor.get(rt3)));
        case 6: return rt_tensor.put(5, project_q(rt_tensor.get(rt0)));
        case 7: return rt_tensor.put(6, project_k(rt_tensor.get(rt0)));
        case 8: return rt_tensor.put(7, project_v(rt_tensor.get(rt0)));
        case 9: return rt_tensor.put(8, project_index(rt_tensor.get(rt0)));
        case 10: return rt_projections.put(2, bundle(rt_tensor.get(rt0), rt_tensor.get(rt1), rt_tensor.get(rt2), rt_tensor.get(rt3)));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_projections.get(rattle::run(rattle::rattle_projections, rt_args, rt_call)));
}
