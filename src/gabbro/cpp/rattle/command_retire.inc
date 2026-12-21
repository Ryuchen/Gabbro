// Rattle-Metal command_retire.rt SHA-256 ec656cdf4984155be5ad0a931a7ee1ffd317eac0132a9557a4a125b299032b30
{
    const unsigned rt_args[] = {unsigned(wait)};
    auto rt_call = [&](unsigned rt_op, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return outstanding();
        case 1: await_front(); return 0;
        case 2: return completed();
        case 3: release_front(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_command_retire, rt_args, rt_call);
}
