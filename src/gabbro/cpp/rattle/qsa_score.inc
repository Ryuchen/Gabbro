// Rattle-Metal qsa_score.rt SHA-256 09360e7e34f54832d2c35fd1e6ed6f54f64fed2e21a01bfee3247cd25afeef8d
{
    rattle::Slots<A, 2> rt_tensor;
    const unsigned rt_args[] = {unsigned(n)};
    auto rt_call = [&](unsigned rt_op, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_tensor.put(0, score_prompt());
        case 1: return rt_tensor.put(1, score_window());
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_qsa_score, rt_args, rt_call)));
}
