// Rattle-Metal draft_chain.rt SHA-256 a522d4b319c7b5164b3db909bf661329fb7f7564aded2b1e5388ee5dc1a1e73f
{
    const unsigned rt_args[] = {unsigned(count), unsigned(proposed), unsigned(priced)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t rt1, uint64_t rt2, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: publish_draft(); return 0;
        case 1: return hidden_rows();
        case 2: last_hidden(unsigned(rt0), unsigned(rt1)); return 0;
        case 3: return chain_position();
        case 4: continue_draft(unsigned(rt0)); return 0;
        case 5: queue_draft(unsigned(rt0), unsigned(rt1)); return 0;
        case 6: return std::bit_cast<uint64_t>(double(confidence_value()));
        case 7: return extend_chain(unsigned(rt0), std::bit_cast<double>(rt1), std::bit_cast<double>(rt2));
        case 8: evaluate_drafts(); return 0;
        case 9: return read_draft(unsigned(rt0));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_draft_chain, rt_args, rt_call);
}
