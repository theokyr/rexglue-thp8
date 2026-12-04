/**
 * @file        tests/unit/gpu/guest_gpu_lifecycle_test.cpp
 * @brief       Strict guest GPU lifecycle (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "rex_test.h"
#include <rex/gpu/guest_gpu_lifecycle.h>

#include <array>
#include <limits>
#include <thread>
#include <vector>

using namespace rex::gpu;
using rex::u32;
using rex::u64;
using rex::u8;

REX_TEST_CASE("Host preload deadline covers work without a returning waiter",
              "[gpu][guest-gpu-lifecycle]") {
  auto lifecycle = std::make_shared<GuestGpuLifecycle>(true);
  auto completion = std::make_shared<GuestGpuCompletion>();
  REQUIRE(StartGuestGpuCompletionDeadline(lifecycle, completion, std::chrono::milliseconds(0)));
  // There is deliberately no preload waiter and no completion signal here.
  const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (!lifecycle->HasFatal() && std::chrono::steady_clock::now() < end)
    std::this_thread::yield();
  REQUIRE(lifecycle->HasFatal());
  GuestGpuFatalRecord record;
  while (!lifecycle->CopyFatal(record) && std::chrono::steady_clock::now() < end)
    std::this_thread::yield();
  REQUIRE(lifecycle->CopyFatal(record));
  CHECK(record.reason == GuestGpuFatalReason::kPreloadFailed);
  CHECK(record.detail == 1);
}

REX_TEST_CASE("Host preload deadline respects completion and prior fatal",
              "[gpu][guest-gpu-lifecycle]") {
  auto lifecycle = std::make_shared<GuestGpuLifecycle>(true);
  auto completion = std::make_shared<GuestGpuCompletion>();
  completion->Signal();
  CHECK(StartGuestGpuCompletionDeadline(lifecycle, completion, std::chrono::milliseconds(0)));
  CHECK_FALSE(lifecycle->HasFatal());
  auto pending = std::make_shared<GuestGpuCompletion>();
  lifecycle->ReportFatal({GuestGpuFatalReason::kImportRejected});
  CHECK_FALSE(StartGuestGpuCompletionDeadline(lifecycle, pending));
  GuestGpuFatalRecord record;
  REQUIRE(lifecycle->CopyFatal(record));
  CHECK(record.reason == GuestGpuFatalReason::kImportRejected);
  auto normal = std::make_shared<GuestGpuLifecycle>(false);
  CHECK(StartGuestGpuCompletionDeadline(normal, pending, std::chrono::milliseconds(0)));
  CHECK_FALSE(normal->HasFatal());
}

REX_TEST_CASE("GPU setup guards distinguish inner success from outer success",
              "[gpu][guest-gpu-lifecycle]") {
  auto lifecycle = std::make_shared<GuestGpuLifecycle>(true);
  SECTION("Both overloads complete without false fatal") {
    {
      GuestGpuSetupGuard outer(lifecycle);
      {
        GuestGpuSetupGuard inner(lifecycle);
        inner.Complete();
      }
      CHECK_FALSE(lifecycle->HasFatal());
      outer.Complete();
    }
    CHECK_FALSE(lifecycle->HasFatal());
  }
  SECTION("Inner success does not mask incomplete outer return") {
    {
      GuestGpuSetupGuard outer(lifecycle);
      {
        GuestGpuSetupGuard inner(lifecycle);
        inner.Complete();
      }
      CHECK_FALSE(lifecycle->HasFatal());
    }
    CHECK(lifecycle->HasFatal());
  }
  SECTION("Exception unwind latches before the caller resumes") {
    try {
      GuestGpuSetupGuard outer(lifecycle);
      GuestGpuSetupGuard inner(lifecycle);
      throw 1;
    } catch (...) {}
    GuestGpuFatalRecord record;
    REQUIRE(lifecycle->CopyFatal(record));
    CHECK(record.reason == GuestGpuFatalReason::kSetupFailed);
  }
  SECTION("Cleanup guard preserves the original failure diagnostics") {
    {
      GuestGpuSetupGuard guard(lifecycle);
      lifecycle->ReportFatal({GuestGpuFatalReason::kImportRejected, 19});
    }
    GuestGpuFatalRecord record;
    REQUIRE(lifecycle->CopyFatal(record));
    CHECK(record.reason == GuestGpuFatalReason::kImportRejected);
    CHECK(record.detail == 19);
  }
  SECTION("Nonstrict and absent lifecycle remain no-ops") {
    auto normal = std::make_shared<GuestGpuLifecycle>(false);
    {
      GuestGpuSetupGuard guard(normal);
      GuestGpuSetupGuard absent(nullptr);
    }
    CHECK_FALSE(normal->HasFatal());
  }
}

REX_TEST_CASE("Strict GPU readiness is explicit and fatal dominates",
              "[gpu][guest-gpu-lifecycle]") {
  GuestGpuLifecycle state(true);
  CHECK(state.ready() == GuestGpuReady::kPending);
  CHECK_FALSE(state.CanResume());
  state.PublishReady();
  CHECK(state.CanResume());
  CHECK(state.ReportFatal({GuestGpuFatalReason::kVariantMissing, 7, 11, 13, 1}));
  CHECK_FALSE(state.CanResume());
  state.PublishReady();
  CHECK(state.ready() == GuestGpuReady::kFailed);
  CHECK(state.ExitCode() == 1);
  CHECK_FALSE(state.ReportFatal({GuestGpuFatalReason::kHostGpuLoss}));
  GuestGpuFatalRecord record;
  REQUIRE(state.CopyFatal(record));
  CHECK(record.reason == GuestGpuFatalReason::kVariantMissing);
  CHECK(record.detail == 7);
  CHECK(record.shader_hash == 11);
  CHECK(record.modification == 13);
  CHECK(record.stage == 1);
}

REX_TEST_CASE("Strict GPU fatal before ready cannot be revived", "[gpu][guest-gpu-lifecycle]") {
  GuestGpuLifecycle state(true);
  CHECK_FALSE(state.ReportFatal({}));
  CHECK(state.ReportFatal({GuestGpuFatalReason::kSetupFailed}));
  state.PublishReady();
  CHECK_FALSE(state.WaitForReady(std::chrono::milliseconds(0)));
  CHECK(state.ready() == GuestGpuReady::kFailed);
}

REX_TEST_CASE("Nonstrict GPU lifecycle never blocks or latches", "[gpu][guest-gpu-lifecycle]") {
  GuestGpuLifecycle state(false);
  CHECK(state.CanResume());
  CHECK(state.WaitForReady(std::chrono::milliseconds(0)));
  CHECK_FALSE(state.ReportFatal({GuestGpuFatalReason::kSetupFailed}));
  CHECK_FALSE(state.HasFatal());
  CHECK(state.ExitCode() == 0);
}

REX_TEST_CASE("Strict GPU readiness timeout is sticky", "[gpu][guest-gpu-lifecycle]") {
  GuestGpuLifecycle state(true);
  CHECK_FALSE(state.WaitForReady(std::chrono::milliseconds(0)));
  state.PublishReady();
  GuestGpuFatalRecord record;
  REQUIRE(state.CopyFatal(record));
  CHECK(record.reason == GuestGpuFatalReason::kReadinessTimeout);
  CHECK_FALSE(state.CanResume());
}

REX_TEST_CASE("GPU fatal first writer publishes one complete scalar record",
              "[gpu][guest-gpu-lifecycle]") {
  GuestGpuLifecycle state(true);
  std::atomic<bool> go{false};
  std::atomic<uint32_t> wins{0};
  std::vector<std::thread> writers;
  for (uint32_t i = 1; i <= 8; ++i)
    writers.emplace_back([&, i] {
      while (!go.load(std::memory_order_acquire))
        std::this_thread::yield();
      if (state.ReportFatal({GuestGpuFatalReason::kPipelineCreationFailed, i, uint64_t(i) * 101,
                             uint64_t(i) * 103, i + 17}))
        wins.fetch_add(1);
    });
  go.store(true, std::memory_order_release);
  for (auto& writer : writers)
    writer.join();
  CHECK(wins.load() == 1);
  GuestGpuFatalRecord record;
  REQUIRE(state.CopyFatal(record));
  CHECK(record.detail >= 1);
  CHECK(record.detail <= 8);
  CHECK(record.shader_hash == uint64_t(record.detail) * 101);
  CHECK(record.modification == uint64_t(record.detail) * 103);
  CHECK(record.stage == record.detail + 17);
}

REX_TEST_CASE("Preload completion survives waiter loss and signals on unwind",
              "[gpu][guest-gpu-lifecycle]") {
  auto waiter = std::make_shared<GuestGpuCompletion>();
  auto queued = waiter;
  CHECK_FALSE(waiter->completed());
  waiter.reset();
  try {
    GuestGpuCompletionGuard guard{*queued};
    throw 1;
  } catch (...) {}
  CHECK(queued->completed());
  queued->Signal();
  CHECK(queued->completed());
}

REX_TEST_CASE("Strict stop deadline is monotonic bounded and cannot be postponed",
              "[gpu][guest-gpu-lifecycle]") {
  GuestGpuStopDeadline deadline;
  CHECK_FALSE(deadline.Expired(10000));
  deadline.Start(100);
  deadline.Start(2000);
  CHECK_FALSE(deadline.Expired(99));
  CHECK_FALSE(deadline.Expired(3099));
  CHECK(deadline.Expired(3100));
  CHECK(deadline.Expired(std::numeric_limits<uint64_t>::max()));
  GuestGpuStopDeadline edge;
  edge.Start(std::numeric_limits<uint64_t>::max() - 3000);
  CHECK(edge.Expired(std::numeric_limits<uint64_t>::max()));
  GuestGpuLifecycle state(true);
  CHECK(state.ClaimHostRelay());
  CHECK_FALSE(state.ClaimHostRelay());
  CHECK(state.ClaimStopWatchdog());
  CHECK_FALSE(state.ClaimStopWatchdog());
  CHECK(state.ExitCode() == 0);
  state.ReportFatal({GuestGpuFatalReason::kHostGpuLoss});
  CHECK(state.ExitCode() == 1);
}
