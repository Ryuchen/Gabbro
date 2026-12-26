// Rattle-Metal cache_write.rt SHA-256 dcd226604b6504c96ac50c271844fd1c0f9136a6ec3d5bf52a1aed16ccb79b3f
{
    const unsigned rt_args[] = {unsigned(rank), unsigned(reuse)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned rt4, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: set_axes(rt0, rt1); return 0;
        case 1: reuse_storage(); return 0;
        case 2: allocate_storage(); return 0;
        case 3: return old_stride(rt0);
        case 4: return new_stride(rt0);
        case 5: return old_stride(rt0);
        case 6: return new_stride(rt0);
        case 7: encode_write(rt0, rt1, rt2, rt3, rt4); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_cache_write, rt_args, rt_call);
}
