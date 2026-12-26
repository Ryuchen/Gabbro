// Rattle-Metal chat_tokens.rt SHA-256 530e49fb31324266cee770a8b01795ec18bd1ec09f297c5d9cac0db411211abf
{
    const unsigned rt_args[] = {unsigned(messages_count), unsigned(tools_count), unsigned(thinking), unsigned(generation), unsigned(end_id), unsigned(tool_begin)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: special(rt0); return 0;
        case 1: system_role(); return 0;
        case 2: effort(rt0); return 0;
        case 3: special(rt0); return 0;
        case 4: newline(); return 0;
        case 5: special(rt0); return 0;
        case 6: system_role(); return 0;
        case 7: tools_intro(); return 0;
        case 8: tool_schema(rt0); return 0;
        case 9: newline(); return 0;
        case 10: tools_end(); return 0;
        case 11: special(rt0); return 0;
        case 12: newline(); return 0;
        case 13: call_example(); return 0;
        case 14: special(rt0); return 0;
        case 15: special(rt0); return 0;
        case 16: newline(); return 0;
        case 17: special(rt0); return 0;
        case 18: message_role(rt0); return 0;
        case 19: return is_assistant();
        case 20: special(rt0); return 0;
        case 21: special(rt0); return 0;
        case 22: content(); return 0;
        case 23: return call_count();
        case 24: special(rt0); return 0;
        case 25: newline(); return 0;
        case 26: tool_call(rt0); return 0;
        case 27: special(rt0); return 0;
        case 28: return is_tool();
        case 29: newline(); return 0;
        case 30: special(rt0); return 0;
        case 31: newline(); return 0;
        case 32: special(rt0); return 0;
        case 33: assistant_role(); return 0;
        case 34: special(rt0); return 0;
        case 35: special(rt0); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_chat_tokens, rt_args, rt_call);
}
