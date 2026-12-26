// Rattle-Metal gdn_input_layout.rt SHA-256 2a56689319e76143a5e56ccae73d0d2b13d1784f80651dc4a57f703e48c35e51
{
    rattle::Slots<std::vector<A>, 1> rt_list;
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned rt3, unsigned rt4, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_list.put(0, prepare(rt0, rt1, rt2, rt3, rt4));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_list.get(rattle::run(rattle::rattle_gdn_input_layout, nullptr, rt_call)));
}
