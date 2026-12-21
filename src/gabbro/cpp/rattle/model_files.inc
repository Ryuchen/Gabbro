// Rattle-Metal model_files.rt SHA-256 553a9e67f7288da0ee390daabfff54ba7b7476fbb4bd1bfe3c7399b18f892f82
{
    const unsigned rt_args[] = {unsigned(precision), unsigned(files)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return tokenizer_exists(rt0);
        case 1: return shards_exist();
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_model_files, rt_args, rt_call);
}
