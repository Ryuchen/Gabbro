#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "mlx/array.h"
#include "mlx/stream.h"
#include "mlx/utils.h"

namespace MTL {
class Buffer;
class CommandBuffer;
} // namespace MTL

namespace omlx::quant_matmul {

class AneLinearModel : public std::enable_shared_from_this<AneLinearModel> {
public:
  ~AneLinearModel();
  AneLinearModel(const AneLinearModel &) = delete;
  AneLinearModel &operator=(const AneLinearModel &) = delete;

  int input_dim() const;
  int output_dim() const;
  int sequence_length() const;
  size_t weight_bytes() const;
  MTL::Buffer *input_buffer(int slot = 0) const;
  MTL::Buffer *output_buffer(int slot = 0) const;

  struct Ticket {
    uint64_t ready;
    uint64_t done;
  };

  struct AsyncSlotTicket {
    int slot = 0;
    uint64_t done_value = 0;
    uint64_t merge_value = 0;
  };

  int next_async_slot();
  void wait_slot_ready_for_reuse(int slot);
  void encode_wait_done(MTL::CommandBuffer *command_buffer, int slot);
  void encode_signal_merge(MTL::CommandBuffer *command_buffer, int slot);
  void submit_fw_async(int slot, void *shared_ready_event, uint64_t ready_value,
                       bool reuse = false);
  void *alloc_ready_signal(uint64_t &out_ready_value);
  void encode_signal_ready(MTL::CommandBuffer *command_buffer,
                           void *ready_event, uint64_t ready_value);
  void attach_pack_error_guard(MTL::CommandBuffer *command_buffer,
                               void *ready_event, uint64_t ready_value);

  Ticket begin(MTL::CommandBuffer *command_buffer);
  void execute(Ticket ticket);
  void wait(Ticket ticket);
  // Retire a ticket whose producer command buffer failed before execute()
  // was ever called: balances the submission counters and wakes waiters
  // without latching the program (the failure is per-submission, typically
  // a request abort, not a program fault).
  void cancel_ticket(Ticket ticket);
  bool has_error();
  // Run one throwaway evaluation to pay the first-run compilation cost at
  // load time instead of inside the first user request. Input contents are
  // irrelevant; the output is discarded.
  void warmup();
  mlx::core::array project_tiles(const mlx::core::array &x);
  mlx::core::array project_shared(const mlx::core::array &x, const mlx::core::array &scale,
                                  const mlx::core::array &routed);
  void project_rows(const void *src, void *dst, int rows);
  void end(MTL::CommandBuffer *command_buffer, Ticket ticket);

private:
  class Impl;
  explicit AneLinearModel(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;

  friend std::shared_ptr<AneLinearModel>
  ane_compile_fp16_linear(std::span<const _Float16>, int, int);
};

bool ane_available();
bool ane_fw_events_available();
std::shared_ptr<AneLinearModel> ane_compile_fp16_linear(
    std::span<const _Float16> weight, int input_dim, int sequence_length);

} // namespace omlx::quant_matmul
