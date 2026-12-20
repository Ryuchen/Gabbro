// Rattle-Metal layout.rt SHA-256 b31fdbff1f98021d66256ef4c80504bd1531705938a13ac4467d17f79a9f4814
{
    rattle::Slots<Block, 2> rt_block;
    const unsigned rt_args[] = {unsigned(layer_id)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned rt4, unsigned rt5) -> unsigned {
        switch (rt_op) {
        case 0: return rt_block.put(0, attention_layout(rt0, rt1, rt2, rt3, rt4, rt5));
        case 1: return rt_block.put(1, gdn_layout(rt0, rt1, rt2, rt3, rt4));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_block.get(rattle::run(rattle::rattle_layout, rt_args, rt_call)));
}
