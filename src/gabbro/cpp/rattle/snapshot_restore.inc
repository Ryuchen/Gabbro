// Rattle-Metal snapshot_restore.rt SHA-256 95728afc75784745fecb2354084398b922030609dd018d78a47d524bb2cbd49b
{
    const unsigned rt_args[] = {unsigned(n)};
    auto rt_call = [&](unsigned rt_op, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return key_matches();
        case 1: return depth_matches();
        case 2: read_state(); return 0;
        case 3: return draft_position();
        case 4: load_tensors(); return 0;
        case 5: return valid();
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_snapshot_restore, rt_args, rt_call);
}
