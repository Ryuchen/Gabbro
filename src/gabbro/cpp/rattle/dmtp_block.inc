// Rattle-Metal dmtp_block.rt SHA-256 94b52f2298c08255a4ea56e8ebce0b9dc7e9b3df1cad9235fe722394755fefc3
{
    const unsigned rt_args[] = {unsigned(count)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: seed(rt0, rt1); return 0;
        case 1: mix_attention(rt0); return 0;
        case 2: mix_mlp(rt0); return 0;
        case 3: select_tail(rt0, rt1); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_dmtp_block, rt_args, rt_call);
}
