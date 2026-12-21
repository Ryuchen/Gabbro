// Rattle-Metal grammar_token.rt SHA-256 2f19c262f960b5002a1254f91724d6f4be995c0271eb9dfab180198ede1eb03a
{
    const unsigned rt_args[] = {unsigned(id), unsigned(first_special), unsigned(empty)};
    auto rt_call = [&](unsigned rt_op, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: append_piece(); return 0;
        case 1: return match_status();
        case 2: mark_complete(); return 0;
        case 3: grammar_error(); return 0;
        case 4: undo_piece(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_grammar_token, rt_args, rt_call);
}
