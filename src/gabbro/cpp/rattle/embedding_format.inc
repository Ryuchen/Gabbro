// Rattle-Metal embedding_format.rt SHA-256 49d5e64b2a758c778422672ad2eeaf7972190b5ba1308e7bc473ad3cf5caebc7
{
    rattle::Slots<A, 2> rt_tensor;
    const unsigned rt_args[] = {unsigned(vocabulary), unsigned(quantized)};
    auto rt_call = [&](unsigned rt_op, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: wrong_vocabulary(); return 0;
        case 1: return rt_tensor.put(0, affine());
        case 2: return rt_tensor.put(1, dense());
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_embedding_format, rt_args, rt_call)));
}
