// Rattle-Metal attention_chunks.rt SHA-256 cf4ce79ea064f9ba4bb822511d5d66f3aa1ba3b6fb1cabd38cbc9ea2e03d0d16
{
    rattle::Slots<A, 3> rt_tensor;
    const unsigned rt_args[] = {unsigned(n), unsigned(offset)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_tensor.put(0, attend_all());
        case 1: attend_part(rt0, rt1, rt2); return 0;
        case 2: return rt_tensor.put(1, single_result());
        case 3: return rt_tensor.put(2, combine_parts());
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_attention_chunks, rt_args, rt_call)));
}
