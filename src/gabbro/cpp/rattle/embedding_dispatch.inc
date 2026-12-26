// Rattle-Metal embedding_dispatch.rt SHA-256 269168e0360ae29a496fba0bffb0f007bd30257a4cf149979cc269cece356afa
{
    rattle::Slots<A, 1> rt_tensor;
    const unsigned rt_args[] = {unsigned(streams), unsigned(bits)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return affine_parameters();
        case 1: missing_parameters(); return 0;
        case 2: select_affine(); return 0;
        case 3: return index_rank();
        case 4: return int_indices();
        case 5: return weight_rank();
        case 6: return half_type();
        case 7: return float_type();
        case 8: invalid_type(); return 0;
        case 9: return dense_width();
        case 10: invalid_dense(); return 0;
        case 11: return valid_affine(rt0);
        case 12: invalid_affine(); return 0;
        case 13: bind_affine(); return 0;
        case 14: return rt_tensor.put(0, project(rt0, rt1));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_embedding_dispatch, rt_args, rt_call)));
}
