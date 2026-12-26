// Rattle-Metal weight_read.rt SHA-256 57206e0f8e68da1b32300d1a6d5a69c6a15ff40024c516e082d4c453dc30acc8
{
    const unsigned rt_args[] = {unsigned(count)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return is_table(rt0);
        case 1: map_table(rt0); return 0;
        case 2: resolve_name(rt0); return 0;
        case 3: return vision_name();
        case 4: return language_name();
        case 5: return draft_name();
        case 6: return shard_name();
        case 7: return nested_draft();
        case 8: load_tensor(rt0); return 0;
        case 9: return convolution();
        case 10: check_conv(rt0, rt1, rt2); return 0;
        case 11: return normalization();
        case 12: check_norm(rt0); return 0;
        case 13: return scales(rt0);
        case 14: read_format(rt0, rt1); return 0;
        case 15: publish_tensor(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_weight_read, rt_args, rt_call);
}
