// Rattle-Metal weight_projection.rt SHA-256 665918e4109b4a987d9a5f9b69a7764b0c9306ef339028d8ba6ae2e6ca0f4df5
{
    rattle::Slots<A, 6> rt_tensor;
    rt_tensor.put(0, x);
    const unsigned rt_args[] = {0, unsigned(quantized), unsigned(adapted), unsigned(activate)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_tensor.put(1, quant_weight(rt_tensor.get(rt0), rt1));
        case 1: return rt_tensor.put(2, quant_weight(rt_tensor.get(rt0), rt1));
        case 2: return rt_tensor.put(3, dense_weight(rt_tensor.get(rt0)));
        case 3: return rt_tensor.put(4, add_adapter(rt_tensor.get(rt0), rt_tensor.get(rt1)));
        case 4: return rt_tensor.put(5, activate_down(rt_tensor.get(rt0)));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_weight_projection, rt_args, rt_call)));
}
