// Rattle-Metal draft_predict.rt SHA-256 6eb17978552d569f4a954c8bccb1e7c87124c50347084d98e6c031a56c1212d9
{
    rattle::Slots<A, 8> rt_tensor;
    rattle::Slots<std::vector<A>, 1> rt_list;
    const unsigned rt_args[] = {unsigned(requested), unsigned(prefix), unsigned(length), unsigned(refresh), unsigned(adapted), unsigned(measure)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return rt_tensor.put(0, full_projection());
        case 1: measure_confidence(rt_tensor.get(rt0), rt1); return 0;
        case 2: return rt_tensor.put(1, top_draft(rt_tensor.get(rt0)));
        case 3: return rt_tensor.put(2, mix_native());
        case 4: return rt_tensor.put(3, coarse_draft(rt_tensor.get(rt0), rt1));
        case 5: rebuild(rt0); return 0;
        case 6: return rt_tensor.put(4, mix_adapted());
        case 7: return rt_tensor.put(5, mix_native());
        case 8: return extra_count();
        case 9: return rt_list.put(0, project_shortlist(rt_tensor.get(rt0), rt1));
        case 10: return rt_tensor.put(6, shortlist_item(rt_list.get(rt0), rt1));
        case 11: return distinct_count();
        case 12: measure_confidence(rt_tensor.get(rt0), rt1); return 0;
        case 13: return rt_tensor.put(7, shortlist_item(rt_list.get(rt0), rt1));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return std::move(rt_tensor.get(rattle::run(rattle::rattle_draft_predict, rt_args, rt_call)));
}
