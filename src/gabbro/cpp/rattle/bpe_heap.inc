// Rattle-Metal bpe_heap.rt SHA-256 f672408cc2443f88f75bb1bc4331e3592ecea778cce4a813f9be13b7658311e8
{
    const unsigned rt_args[] = {unsigned(size), unsigned(push), unsigned(sentinel)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return before(rt0, rt1);
        case 1: exchange(rt0, rt1); return 0;
        case 2: exchange(rt0, rt1); return 0;
        case 3: return take_first();
        case 4: return before(rt0, rt1);
        case 5: return before(rt0, rt1);
        case 6: exchange(rt0, rt1); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_bpe_heap, rt_args, rt_call);
}
