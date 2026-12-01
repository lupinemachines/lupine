#include "context_acquire_retry.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace {

constexpr int kSuccess = 0;
constexpr int kOom = 2;
constexpr int kInvalidDevice = 101;

void expect(bool condition, const char *message) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", message);
    std::exit(EXIT_FAILURE);
  }
}

void test_immediate_success() {
  size_t calls = 0;
  size_t retries = 99;
  int clock_calls = 0;
  auto now = [&] {
    ++clock_calls;
    return std::chrono::steady_clock::time_point{};
  };
  int result = lupine::retry_context_acquire_on_oom_with_clock(
      kOom,
      [&] {
        ++calls;
        return kSuccess;
      },
      256, std::chrono::milliseconds(500), now, &retries);
  expect(result == kSuccess, "immediate success returns kSuccess");
  expect(calls == 1, "immediate success invokes acquire once");
  expect(retries == 0, "immediate success reports 0 retries");
  expect(clock_calls == 0, "immediate success does not read the clock");
}

void test_non_oom_error_does_not_retry() {
  size_t calls = 0;
  size_t retries = 99;
  int result = lupine::retry_context_acquire_on_oom(
      kOom,
      [&] {
        ++calls;
        return kInvalidDevice;
      },
      256, std::chrono::milliseconds(1000), &retries);
  expect(result == kInvalidDevice, "non-OOM error is returned unchanged");
  expect(calls == 1, "non-OOM error invokes acquire once");
  expect(retries == 0, "non-OOM error reports 0 retries");
}

void test_transient_oom_recovers() {
  const size_t fail_counts[] = {1, 20, 85};
  for (size_t fail_count : fail_counts) {
    size_t calls = 0;
    size_t retries = 0;
    auto fake_now = std::chrono::steady_clock::time_point{};
    auto now = [&] {
      fake_now += std::chrono::milliseconds(1);
      return fake_now;
    };
    int result = lupine::retry_context_acquire_on_oom_with_clock(
        kOom,
        [&] {
          ++calls;
          return calls <= fail_count ? kOom : kSuccess;
        },
        256, std::chrono::milliseconds(500), now, &retries);
    expect(result == kSuccess, "transient OOM recovers with kSuccess");
    expect(calls == fail_count + 1, "transient OOM makes fail_count+1 calls");
    expect(retries == fail_count, "transient OOM reports exact retry count");
  }
}

void test_persistent_oom_stops_at_retry_cap() {
  size_t calls = 0;
  size_t retries = 0;
  auto now = [] { return std::chrono::steady_clock::time_point{}; };
  int result = lupine::retry_context_acquire_on_oom_with_clock(
      kOom,
      [&] {
        ++calls;
        return kOom;
      },
      10, std::chrono::milliseconds(500), now, &retries);
  expect(result == kOom, "persistent OOM returns kOom");
  expect(calls == 11, "retry cap invokes acquire 1 + max_retries times");
  expect(retries == 10, "retry cap reports max_retries");
}

void test_persistent_oom_stops_at_time_budget() {
  size_t calls = 0;
  size_t retries = 0;
  auto fake_now = std::chrono::steady_clock::time_point{};
  bool first_clock_read = true;
  auto now = [&] {
    if (first_clock_read) {
      first_clock_read = false;
      return fake_now;
    }
    auto current = fake_now;
    fake_now += std::chrono::milliseconds(125);
    return current;
  };
  // Budget is 500ms. Clock returns 0 (deadline=500), then 0 (<500, retry 1),
  // 125 (<500, retry 2), 250 (<500, retry 3), 375 (<500, retry 4),
  // 500 (not <500, stop).
  int result = lupine::retry_context_acquire_on_oom_with_clock(
      kOom,
      [&] {
        ++calls;
        return kOom;
      },
      256, std::chrono::milliseconds(500), now, &retries);
  expect(result == kOom, "budget exhaustion returns kOom");
  expect(retries == 4, "budget exhaustion stops at deadline");
  expect(calls == 5, "budget exhaustion invokes acquire 1 + retries times");
}

void test_zero_limits_do_not_retry() {
  size_t calls = 0;
  size_t retries = 99;
  int r1 = lupine::retry_context_acquire_on_oom(
      kOom,
      [&] {
        ++calls;
        return kOom;
      },
      0, std::chrono::milliseconds(500), &retries);
  expect(r1 == kOom && calls == 1 && retries == 0,
         "max_retries=0 does not retry");

  calls = 0;
  retries = 99;
  int r2 = lupine::retry_context_acquire_on_oom(
      kOom,
      [&] {
        ++calls;
        return kOom;
      },
      256, std::chrono::milliseconds(0), &retries);
  expect(r2 == kOom && calls == 1 && retries == 0,
         "retry_budget=0 does not retry");
}

void test_null_retries_out_and_default_clock() {
  size_t calls = 0;
  int result = lupine::retry_context_acquire_on_oom(kOom, [&] {
    ++calls;
    return calls < 3 ? kOom : kSuccess;
  });
  expect(result == kSuccess, "default overload recovers");
  expect(calls == 3, "default overload retries twice");

  calls = 0;
  int explicit_null = lupine::retry_context_acquire_on_oom(
      kOom,
      [&] {
        ++calls;
        return calls < 2 ? kOom : kSuccess;
      },
      256, std::chrono::milliseconds(500), nullptr);
  expect(explicit_null == kSuccess && calls == 2,
         "explicit nullptr retries_out compiles and recovers");
}

} // namespace

int main() {
  test_immediate_success();
  test_non_oom_error_does_not_retry();
  test_transient_oom_recovers();
  test_persistent_oom_stops_at_retry_cap();
  test_persistent_oom_stops_at_time_budget();
  test_zero_limits_do_not_retry();
  test_null_retries_out_and_default_clock();
  std::puts("PASS: context_acquire_retry_test");
  return EXIT_SUCCESS;
}
