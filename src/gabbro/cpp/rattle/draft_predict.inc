// Rattle-Metal draft_predict.rt SHA-256 ce4353e38cb31595ee2b987c29c0fd1a09bee7821259b3e25424abc0f076c51c
{
    rattle::Slots<A, 6> rt_tensor;
    rattle::Slots<std::vector<A>, 1> rt_list;
    const unsigned rt_args[] = {unsigned(requested), unsigned(prefix), unsigned(length), unsigned(refresh), unsigned(adapted), unsigned(measure)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_tensor.put(0, full_projection());
        case 1: measure_confidence(rt_tensor.get(rt0), rt1); return 0;
        case 2: return rt_tensor.put(1, top_draft(rt_tensor.get(rt0)));
        case 3: rebuild(rt0); return 0;
        case 4: return rt_tensor.put(2, mix_adapted());
        case 5: return rt_tensor.put(3, mix_native());
        case 6: return extra_count();
        case 7: return rt_list.put(0, project_shortlist(rt_tensor.get(rt0), rt1));
        case 8: return rt_tensor.put(4, shortlist_item(rt_list.get(rt0), rt1));
        case 9: return distinct_count();
        case 10: measure_confidence(rt_tensor.get(rt0), rt1); return 0;
        case 11: return rt_tensor.put(5, shortlist_item(rt_list.get(rt0), rt1));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_draft_predict, rt_args, rt_call)));
}
