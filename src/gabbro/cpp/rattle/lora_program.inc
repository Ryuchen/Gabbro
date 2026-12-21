// Rattle-Metal lora_program.rt SHA-256 f57bb1919fff66ce2ec2ddb360562ddd9d0cf10a1b9af05dea6fe6d4f24f284e
{
    rattle::Slots<A, 1> rt_tensor;
    const unsigned rt_args[] = {unsigned(m), unsigned(k), unsigned(rank), unsigned(n)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t rt1, uint64_t rt2, uint64_t rt3, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return valid_io();
        case 1: invalid_type(); return 0;
        case 2: return half_weight();
        case 3: prepare(unsigned(rt0), unsigned(rt1)); return 0;
        case 4: return bfloat_weight();
        case 5: prepare(unsigned(rt0), unsigned(rt1)); return 0;
        case 6: return float_weight();
        case 7: prepare(unsigned(rt0), unsigned(rt1)); return 0;
        case 8: invalid_type(); return 0;
        case 9: project(unsigned(rt0), unsigned(rt1), unsigned(rt2), unsigned(rt3)); return 0;
        case 10: project(unsigned(rt0), unsigned(rt1), unsigned(rt2), unsigned(rt3)); return 0;
        case 11: return rt_tensor.put(0, result(rt0));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_lora_program, rt_args, rt_call)));
}
