// Rattle-Metal model_config.rt SHA-256 23ebaf499dfdc7bd19b438f2d139ef9e318e30f99eac72b8a6fb326b043afa42
{
    const unsigned rt_args[] = {unsigned(family), unsigned(affine), unsigned(bits), unsigned(depth)};
    auto rt_call = [&](unsigned rt_op, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return hidden_size();
        case 1: return num_hidden_layers();
        case 2: return num_attention_heads();
        case 3: return num_key_value_heads();
        case 4: return head_dim();
        case 5: return vocab_size();
        case 6: return num_experts();
        case 7: return num_experts_per_tok();
        case 8: return moe_intermediate_size();
        case 9: return split_ngram_parts();
        case 10: return mtp_num_hidden_layers();
        case 11: return group_size();
        case 12: return head_bits();
        case 13: return draft_bits();
        case 14: return draft_bits();
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_model_config, rt_args, rt_call);
}
