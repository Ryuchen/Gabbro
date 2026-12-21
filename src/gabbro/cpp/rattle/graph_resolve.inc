// Rattle-Metal graph_resolve.rt SHA-256 98f4fdcb8bd665953e7900ab9a5a217a8dfc91581786d6a50dfd38c7a7266d01
{
    const unsigned rt_args[] = {unsigned(known), unsigned(inputs)};
    auto rt_call = [&](unsigned rt_op, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: return known_slot();
        case 1: mark_input(); return 0;
        case 2: attach_known(); return 0;
        case 3: return has_primitive();
        case 4: return scheduled();
        case 5: attach_constant(); return 0;
        case 6: push_frame(); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_graph_resolve, rt_args, rt_call);
}
