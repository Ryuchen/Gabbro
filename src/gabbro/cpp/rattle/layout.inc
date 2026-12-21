// Rattle-Metal layout.rt SHA-256 6595e44028f732c104e9c60749033e4f298737954f38fbc39b12b0ac9cac163c
{
    rattle::Slots<Block, 2> rt_block;
    const unsigned rt_args[] = {unsigned(layer_id)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned rt4, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: attention_weight(rt0, rt1, rt2); return 0;
        case 1: attention_weight(rt0, rt1, rt2); return 0;
        case 2: attention_weight(rt0, rt1, rt2); return 0;
        case 3: attention_weight(rt0, rt1, rt2); return 0;
        case 4: attention_weight(rt0, rt1, rt2); return 0;
        case 5: return rt_block.put(0, attention_layout(rt0));
        case 6: return rt_block.put(1, gdn_layout(rt0, rt1, rt2, rt3, rt4));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_block.get(rattle::run(rattle::rattle_layout, rt_args, rt_call)));
}
