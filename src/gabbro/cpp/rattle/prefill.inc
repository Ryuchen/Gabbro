// Rattle-Metal prefill.rt SHA-256 62303490b831ae38266aace989c52573c4b83ae45d9645ebeb656977b5f976ee
{
    const unsigned rt_args[] = {unsigned(size), unsigned(chunk), unsigned(cached), unsigned(store), unsigned(mtp), unsigned(external)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: forward_prompt(rt0, rt1); return 0;
        case 1: commit_prompt(rt0); return 0;
        case 2: save_prompt(); return 0;
        case 3: return first_token();
        case 4: seed_draft(rt0); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_prefill, rt_args, rt_call);
}
