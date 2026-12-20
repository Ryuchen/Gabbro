// Rattle-Metal gemm_layout.rt SHA-256 00b232d93437ff5259272c6539fc57da048e182892fe987f7d7baae92d489812
{
    rattle::Slots<GemmLayout, 1> rt_gemm;
    const unsigned rt_args[] = {unsigned(m), unsigned(n), unsigned(bits), unsigned(experts)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_gemm.put(0, gemm_schedule(rt0, rt1, rt2, rt3));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_gemm.get(rattle::run(rattle::rattle_gemm_layout, rt_args, rt_call)));
}
