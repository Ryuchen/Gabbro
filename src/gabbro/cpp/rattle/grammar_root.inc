// Rattle-Metal grammar_root.rt SHA-256 29ca1c8b458bc23ca6840c9bf67ed1be9586293e27b92f76738c2f5d01a1e41c
{
    const unsigned rt_args[] = {unsigned(generic), unsigned(constrained)};
    auto rt_call = [&](unsigned rt_op, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: generic_object(); return 0;
        case 1: unsupported_format(); return 0;
        case 2: return object_type();
        case 3: return schema_size();
        case 4: invalid_schema(); return 0;
        case 5: compile_schema(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_grammar_root, rt_args, rt_call);
}
