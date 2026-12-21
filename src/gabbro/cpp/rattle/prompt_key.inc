// Rattle-Metal prompt_key.rt SHA-256 6d0686cc42ff662f1e79bf394b04af28659c051ae541ced5a3120b4b19d179fe
{
    const unsigned rt_args[] = {unsigned(end), unsigned(minimum)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return key_token(unsigned(rt0));
        case 1: finish_key(rt0); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_prompt_key, rt_args, rt_call);
}
