#pragma once
namespace rattle {
struct Commit { unsigned offset, accepted, prev, older, checkpoint, ple; bool restore; };
struct Range { unsigned begin, end; };
// Generated from settle.rt, SHA-256 d8065b54bb2902264bddfcdb30df41867654176615628e3b8951ab8386da894a
inline void settle(unsigned end, unsigned width, unsigned keep, unsigned first, const int* input, Commit& plan) {
    plan.offset = (end - (width - keep)); plan.accepted = (keep - 1u);
    auto v36 = unsigned(input[(keep - 1u)]);
    auto s38 = v36;
    auto s40 = first;
    if (keep > 1u) {
        auto v55 = unsigned(input[(keep - 2u)]);
        s40 = v55;
    }
    if (s38 == 248044u) {
        s40 = s38;
    }
    plan.prev = s38; plan.older = s40;
    if (keep < width) {
        plan.checkpoint = (keep - 1u); plan.ple = keep; plan.restore = true;
    }
}
// Generated from verify.rt, SHA-256 4cbea7046ff1e6a14290b2c855fee20965ce143ee206051812e5299b2ddbde40
inline unsigned verify(unsigned width, unsigned consumed, unsigned drawn, const int* input) {
    if (consumed == width) {
        return 0u;
    }
    auto v23 = unsigned(input[consumed]);
    return unsigned((v23 == drawn));
}
// Generated from checkpoint.rt, SHA-256 0844676b3b16acc8e1592ad5b91ffa2aa4068370131dbc67843db771dfca68f7
inline unsigned checkpoint(unsigned end, unsigned size, unsigned chunk) {
    if (end == size) {
        return 1u;
    }
    if (end < 1024u) {
        return 0u;
    }
    if ((end % chunk) > 0u) {
        return 0u;
    }
    return unsigned(((end & (end - 1u)) == 0u));
}
// Generated from resume.rt, SHA-256 7158e6b4ffdb33e8ee0d1bbc0258b8c974578ceb6be4004fc6b996cb966d25cd
inline unsigned resume(unsigned size, unsigned cached, unsigned draft, Range& range) {
    if (size == cached) {
        range.begin = (draft + 1u); range.end = size;
        return 1u;
    }
    range.begin = (draft + 1u); range.end = (cached + 1u);
    return 0u;
}
// Generated from delivery.rt, SHA-256 63d5bebffd17b44ccc7067da2119541b3a2f5bbace959c1935449347ba97ee61
template<class Emit>
inline unsigned delivery(unsigned id, unsigned generated, unsigned limit, Emit& emit) {
    if (id == 248046u) {
        return 0u;
    }
    if (id == 248044u) {
        return 0u;
    }
    auto v37 = unsigned(bool(emit(id)));
    if (v37 == 0u) {
        return 0u;
    }
    if (generated >= limit) {
        return 1u;
    }
    return 2u;
}
}
