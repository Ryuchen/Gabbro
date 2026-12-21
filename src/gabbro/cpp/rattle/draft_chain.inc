// Rattle-Metal draft_chain.rt SHA-256 54bb69b587008653e8fe5373078795d560fc23307f5746696ebc8752fe777ad0
{
    const unsigned rt_args[] = {unsigned(count), unsigned(proposed), unsigned(priced)};
    auto rt_call = [&](unsigned rt_op, uint64_t rt0, uint64_t rt1, uint64_t rt2, uint64_t, uint64_t, uint64_t) -> uint64_t {
        switch (rt_op) {
        case 0: publish_draft(); return 0;
        case 1: publish_draft(); return 0;
        case 2: return hidden_rows();
        case 3: last_hidden(unsigned(rt0), unsigned(rt1)); return 0;
        case 4: return chain_position();
        case 5: continue_draft(unsigned(rt0)); return 0;
        case 6: queue_draft(unsigned(rt0), unsigned(rt1)); return 0;
        case 7: return std::bit_cast<uint64_t>(double(confidence_value()));
        case 8: return extend_chain(unsigned(rt0), std::bit_cast<double>(rt1), std::bit_cast<double>(rt2));
        case 9: evaluate_drafts(); return 0;
        case 10: return read_draft(unsigned(rt0));
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_draft_chain, rt_args, rt_call);
}
