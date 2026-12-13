#pragma once
#include <coroutine>
#include <exception>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <utility>

// Suspension keeps the model's normal streaming and cancellation boundaries.
struct Loop {
  struct promise_type;
  using Handle = std::coroutine_handle<promise_type>;
  struct promise_type {
    nb::object packet;
    std::exception_ptr error;
    Loop get_return_object() { return Loop(Handle::from_promise(*this)); }
    std::suspend_always initial_suspend() noexcept { return {}; }
    std::suspend_always final_suspend() noexcept { return {}; }
    std::suspend_always yield_value(nb::object p) {
      packet = std::move(p);
      return {};
    }
    void unhandled_exception() { error = std::current_exception(); }
    void return_void() {}
  };
  Handle h;
  explicit Loop(Handle frame) : h(frame) {}
  Loop(const Loop &) = delete;
  Loop(Loop &&other) noexcept : h(std::exchange(other.h, nullptr)) {}
  ~Loop() { close(); }
  void close() {
    if (h) {
      h.destroy();
      h = nullptr;
    }
  }
  nb::object next() {
    if (!h || h.done())
      throw nb::stop_iteration();
    h.resume();
    if (h.promise().error)
      std::rethrow_exception(h.promise().error);
    if (h.done())
      throw nb::stop_iteration();
    return std::move(h.promise().packet);
  }
};

template <bool Adaptive>
static Loop decode(nb::object backend, A token, A drafts, int budget) {
  if (budget <= 0)
    throw std::invalid_argument("invalid token budget");
  bool copy = false;
  while (budget > 0) {
    int k = static_cast<int>(drafts.size());
    if (k < (Adaptive ? 0 : 1) || k > 15 || drafts.ndim() != 1 || token.ndim() != 1 ||
        token.size() != 1 || drafts.dtype() != mx::uint32 ||
        token.dtype() != mx::uint32)
      throw std::invalid_argument("invalid MTP inputs");
    auto input = mx::reshape(mx::concatenate(V{token, drafts}, 0), {1, k + 1});
    auto pred =
        nb::cast<std::tuple<A, A, nb::object>>(backend.attr("forward")(input));
    auto &[logits, hidden, rollback] = pred;
    if (logits.ndim() != 3 || logits.shape(0) != 1 ||
        logits.shape(1) != k + 1 || hidden.ndim() != 3 ||
        hidden.shape(0) != 1 || hidden.shape(1) != k + 1)
      throw std::invalid_argument("incorrect verify shapes");
    // Match greedy sampling in the logits dtype, including ties after
    // normalization.
    auto rows = mx::reshape(logits, {k + 1, logits.shape(-1)});
    auto lp = mx::subtract(rows, mx::logsumexp(rows, -1, true));
    auto ids = mx::concatenate(V{mx::argmax(lp, -1), drafts}, 0);
    {
      nb::gil_scoped_release release;
      mx::eval(ids);
    }
    const auto *p = ids.data<uint32_t>();
    int m = 0;
    while (m < k && p[m] == p[k + 1 + m])
      ++m;
    if constexpr (Adaptive)
      backend.attr("verified")();
    int accepted = std::min(m, budget - 1);
    bool stop = false;
    for (int i = 0; i <= accepted; ++i) {
      if (nb::cast<bool>(backend.attr("stop")(p[i]))) {
        accepted = i;
        stop = true;
        break;
      }
    }
    int n = accepted + 1;
    std::vector<uint32_t> picked(p, p + n);
    nb::list emitted;
    for (int i = 0; i < n; ++i) {
      auto row = mx::reshape(mx::slice(lp, {i, 0}, {i + 1, lp.shape(-1)}),
                             {lp.shape(-1)});
      emitted.append(nb::make_tuple(
          p[i], row,
          i < accepted ? "draft" : (accepted == k ? "bonus" : "verify")));
    }
    budget -= n;
    bool done = stop || !budget;
    // The MTP cache can advance independently of the trunk rollback.
    A committed(picked.begin(), {n}, mx::uint32);
    token = mx::slice(committed, {n - 1}, {n});
    bool was_copy = copy;
    if constexpr (Adaptive)
      backend.attr("record")(was_copy, accepted, k);
    if (!done) {
      auto h = mx::slice(hidden, {0, 0, 0}, {1, n, hidden.shape(2)});
      auto answer = nb::cast<nb::tuple>(backend.attr("head")(
          h, mx::reshape(committed, {1, n}), picked, was_copy, accepted, k));
      if constexpr (Adaptive) {
        drafts = nb::cast<A>(answer[0]);
        copy = nb::cast<bool>(answer[1]);
      } else if (answer.size() == 1) {
        drafts = nb::cast<A>(answer[0]);
        copy = true;
      } else if (answer.size() == 2) {
        auto cand = nb::cast<A>(answer[0]);
        auto scores = nb::cast<A>(answer[1]);
        drafts = mx::astype(
            mx::take(mx::reshape(cand, {-1}), mx::argmax(scores, -1)),
            mx::uint32);
        copy = false;
      } else
        throw std::invalid_argument("incorrect MTP proposal");
      if constexpr (!Adaptive)
        mx::async_eval(drafts);
    }
    backend.attr("commit")(rollback, accepted, k);
    co_yield nb::make_tuple(emitted, token, drafts, was_copy, copy, done, k);
    if (done)
      co_return;
  }
}
