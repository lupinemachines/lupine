#ifndef LUPINE_CONTEXT_ACQUIRE_RETRY_H
#define LUPINE_CONTEXT_ACQUIRE_RETRY_H

#include <chrono>
#include <cstddef>

namespace lupine {

// On datacenter GPUs (e.g. A100/H100) running CUDA forward-compat drivers
// inside PID-namespaced checkpoint workers, initial context acquisition can
// hit transient CUDA_ERROR_OUT_OF_MEMORY across internal driver handle-space
// collisions. Each failed call advances the internal counter by one, so tight
// server-side retries clear collisions in milliseconds without extra client
// round trips, while bounding both count and wall-clock time so genuine VRAM
// exhaustion still fails promptly.
constexpr size_t kContextAcquireOomMaxRetries = 256;
constexpr auto kContextAcquireOomRetryBudget = std::chrono::milliseconds(500);

template <typename Result, typename AcquireFn, typename Clock>
Result retry_context_acquire_on_oom_with_clock(
    Result oom_error, AcquireFn &&acquire, size_t max_retries,
    std::chrono::milliseconds retry_budget, Clock &&now,
    size_t *retries_out = nullptr) {
  size_t retries = 0;
  Result result = acquire();
  if (result == oom_error && max_retries > 0 && retry_budget.count() > 0) {
    const auto deadline = now() + retry_budget;
    while (result == oom_error && retries < max_retries && now() < deadline) {
      ++retries;
      result = acquire();
    }
  }
  if (retries_out != nullptr) {
    *retries_out = retries;
  }
  return result;
}

template <typename Result, typename AcquireFn>
Result retry_context_acquire_on_oom(
    Result oom_error, AcquireFn &&acquire,
    size_t max_retries = kContextAcquireOomMaxRetries,
    std::chrono::milliseconds retry_budget = kContextAcquireOomRetryBudget,
    size_t *retries_out = nullptr) {
  return retry_context_acquire_on_oom_with_clock(
      oom_error, static_cast<AcquireFn &&>(acquire), max_retries, retry_budget,
      [] { return std::chrono::steady_clock::now(); }, retries_out);
}

} // namespace lupine

#endif
