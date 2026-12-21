// Rattle-Metal grammar_schema.rt SHA-256 627e95f4f56269ff0c2d9b05a0d9b212056e05608f2616c3639a207565eec3be
{
    const unsigned rt_args[] = {unsigned(constant), unsigned(choices), unsigned(primitives), unsigned(keywords)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return has_keyword();
        case 1: return recognizes(rt0);
        case 2: reject_keyword(); return 0;
        case 3: next_keyword(); return 0;
        case 4: constant_value(); return 0;
        case 5: return choice_count();
        case 6: empty_enum(); return 0;
        case 7: begin_choices(); return 0;
        case 8: separator(); return 0;
        case 9: choice(rt0); return 0;
        case 10: end_choices(); return 0;
        case 11: read_type(); return 0;
        case 12: return primitive(rt0);
        case 13: emit_primitive(rt0); return 0;
        case 14: return is_array();
        case 15: return read_item();
        case 16: complex_array(); return 0;
        case 17: emit_array(); return 0;
        case 18: return is_object();
        case 19: unsupported_type(); return 0;
        case 20: return has_properties();
        case 21: return has_required();
        case 22: missing_fields(); return 0;
        case 23: return property_count();
        case 24: return required_count();
        case 25: missing_fields(); return 0;
        case 26: begin_object(); return 0;
        case 27: return read_field(rt0);
        case 28: duplicate_field(); return 0;
        case 29: field_separator(); return 0;
        case 30: emit_field(); return 0;
        case 31: end_object(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_grammar_schema, rt_args, rt_call);
}
