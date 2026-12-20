#pragma once
#include "host.h"
namespace rattle {
extern "C" unsigned rattle_attention(void*, const unsigned*, Dispatch);
extern "C" unsigned rattle_attention_chunks(void*, const unsigned*, Dispatch);
extern "C" unsigned rattle_attention_dispatch(void*, const unsigned*, Dispatch);
extern "C" unsigned rattle_confirm_token(void*, const unsigned*, Dispatch);
extern "C" unsigned rattle_decode_round(void*, const unsigned*, Dispatch);
extern "C" unsigned rattle_decode_window(unsigned, unsigned, unsigned, unsigned);
extern "C" unsigned rattle_dense_dispatch(void*, const unsigned*, Dispatch);
extern "C" unsigned rattle_dense_parts(unsigned, unsigned, unsigned);
extern "C" unsigned rattle_draft(void*, const unsigned*, Dispatch);
extern "C" unsigned rattle_draft_chain(void*, const unsigned*, Dispatch);
extern "C" unsigned rattle_draft_vocab(unsigned, unsigned, unsigned, unsigned, unsigned);
extern "C" unsigned rattle_experts(void*, const unsigned*, Dispatch);
extern "C" unsigned rattle_gdn(void*, const unsigned*, Dispatch);
extern "C" unsigned rattle_gemm_layout(void*, const unsigned*, Dispatch);
extern "C" unsigned rattle_generation_window(void*, const unsigned*, Dispatch);
extern "C" unsigned rattle_graph_action(void*, const unsigned*, Dispatch);
extern "C" unsigned rattle_graph_fence(void*, const unsigned*, Dispatch);
extern "C" unsigned rattle_graph_slot(void*, const unsigned*, Dispatch);
extern "C" unsigned rattle_graph_slots(void*, const unsigned*, Dispatch);
extern "C" unsigned rattle_graph_unpack(void*, const unsigned*, Dispatch);
extern "C" unsigned rattle_layer(void*, const unsigned*, Dispatch);
extern "C" unsigned rattle_layout(void*, const unsigned*, Dispatch);
extern "C" unsigned rattle_mix_layout(void*, const unsigned*, Dispatch);
extern "C" unsigned rattle_model_pass(void*, const unsigned*, Dispatch);
extern "C" unsigned rattle_partitions(unsigned);
extern "C" unsigned rattle_ple(void*, const unsigned*, Dispatch);
extern "C" unsigned rattle_prefill(void*, const unsigned*, Dispatch);
extern "C" unsigned rattle_projections(void*, const unsigned*, Dispatch);
extern "C" unsigned rattle_proposal_window(void*, const unsigned*, Dispatch);
extern "C" unsigned rattle_quant_projection(void*, const unsigned*, Dispatch);
extern "C" unsigned rattle_restore(void*, const unsigned*, Dispatch);
extern "C" unsigned rattle_router_layout(void*, const unsigned*, Dispatch);
extern "C" unsigned rattle_sample_token(void*, const unsigned*, Dispatch);
extern "C" unsigned rattle_selection(void*, const unsigned*, Dispatch);
extern "C" unsigned rattle_split_layout(void*, const unsigned*, Dispatch);
extern "C" unsigned rattle_stack(void*, const unsigned*, Dispatch);
extern "C" unsigned rattle_verification_depth(unsigned, unsigned);
extern "C" unsigned rattle_checkpoint(unsigned, unsigned, unsigned);
extern "C" unsigned rattle_delivery(void*, const unsigned*, Dispatch);
extern "C" unsigned rattle_resume(void*, const unsigned*, Dispatch);
extern "C" unsigned rattle_settle(void*, const unsigned*, Dispatch);
extern "C" unsigned rattle_verify(void*, const unsigned*, Dispatch);
}
