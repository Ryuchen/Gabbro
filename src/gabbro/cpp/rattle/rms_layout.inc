// Rattle-Metal rms_layout.rt SHA-256 a02105189030b56cffcf9627d1380fefa468d4ef5d3556a594ba6df2c4a43344
{
    rattle::Slots<A, 1> rt_tensor;
    const unsigned rt_args[] = {unsigned(heads), unsigned(row), unsigned(pitch), unsigned(rotate), unsigned(width)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t rt1, uint64_t rt2, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return elements();
        case 1: return rank();
        case 2: return axis(unsigned(rt0));
        case 3: return half_input();
        case 4: invalid_projection(); return 0;
        case 5: return axis(unsigned(rt0));
        case 6: reshape(unsigned(rt0), unsigned(rt1), unsigned(rt2)); return 0;
        case 7: bind_inputs(); return 0;
        case 8: bind_position(); return 0;
        case 9: return rt_tensor.put(0, execute(rt0, unsigned(rt1), unsigned(rt2)));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_rms_layout, rt_args, rt_call)));
}
