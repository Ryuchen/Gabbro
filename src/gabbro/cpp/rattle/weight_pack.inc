// Rattle-Metal weight_pack.rt SHA-256 8c7d34f51518a31d8567085699b973c7d511933ad466793ad788a2f795430763
{
    const unsigned rt_args[] = {unsigned(count), unsigned(routed)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t rt1, uint64_t rt2, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: select_component(unsigned(rt0)); return 0;
        case 1: return part_rank();
        case 2: return part_rows(unsigned(rt0), unsigned(rt1));
        case 3: return part_bytes(unsigned(rt0));
        case 4: allocate(unsigned(rt0), unsigned(rt1), rt2); return 0;
        case 5: return experts();
        case 6: return part_bytes(unsigned(rt0));
        case 7: copy_part(unsigned(rt0), rt1, rt2); return 0;
        case 8: publish(); return 0;
        case 9: retire(unsigned(rt0)); return 0;
        case 10: alias(unsigned(rt0), rt1); return 0;
        case 11: return part_size(unsigned(rt0));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_weight_pack, rt_args, rt_call);
}
