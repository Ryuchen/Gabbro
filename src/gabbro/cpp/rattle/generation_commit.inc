// Rattle-Metal generation_commit.rt SHA-256 809bb4c20f4406146b2725b5c49e0aaa8cc888483eacdecd67ee120e006d71bd
{
    const unsigned rt_args[] = {unsigned(restore), unsigned(accepted)};
    auto rt_call = [&](unsigned rt_op, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: update_history(); return 0;
        case 1: restore_states(); return 0;
        case 2: clear_checkpoints(); return 0;
        case 3: end_verification(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_generation_commit, rt_args, rt_call);
}
