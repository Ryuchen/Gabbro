// Rattle-Metal model_shards.rt SHA-256 3bd1b38531b6a05f8a14c70d0f695301d3ca235ea846143b210a4d5ca344445c
{
    const unsigned rt_args[] = {unsigned(count)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return visit_shard(rt0);
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_model_shards, rt_args, rt_call);
}
