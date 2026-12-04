/**
 * @file        rex/gpu/guest_gpu_lifecycle.h
 * @brief       Strict shader pack lifecycle of the guest GPU (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

// THP8: fork a38c1772 (0091-strict-spirv-pack-guest-gpu-lifecycle) and e32e664f
// (0092-strict-missing-shader-capture). The lifecycle is header only so the kernel, which does not
// link rexgpu, can gate the title launch on it through IGraphicsControl.

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <memory>
#include <thread>

#include <rex/gpu/guest_gpu_missing_shader.h>
#include <rex/platform.h>
#include <rex/types.h>

namespace rex::gpu {

enum class GuestGpuFatalReason : u32 {
  kNone,
  kPackActivation,
  kProfileMismatch,
  kVariantMissing,
  kUnsupportedScope,
  kImportRejected,
  kShaderModuleFailed,
  kPipelineCreationFailed,
  kShaderIdentityConflict,
  kPersistentCacheRejected,
  kSetupFailed,
  kWorkerCreateFailed,
  kPreloadFailed,
  kReadinessTimeout,
  kUnsupportedBackend,
  kHostGpuLoss,
  kHostRelayFailed,
  kLaunchRejected,
};

/**
 * Owned scalars only. Reporting is safe from GPU, preload and issue workers: no allocation,
 * logging, callback, UI dispatch, mutex or waiting is permitted.
 */
struct GuestGpuFatalRecord {
  GuestGpuFatalReason reason = GuestGpuFatalReason::kNone;
  u32 detail = 0;
  u64 shader_hash = 0;
  u64 modification = 0;
  u32 stage = 0;
};

enum class GuestGpuReady : u32 { kPending, kReady, kFailed };

class GuestGpuLifecycle final {
 public:
  explicit GuestGpuLifecycle(bool strict) noexcept : strict_(strict) {}

  bool strict() const noexcept { return strict_; }

  /** Latches the first fatal record. A nonstrict lifecycle never latches. */
  bool ReportFatal(const GuestGpuFatalRecord& record) noexcept {
    if (!strict_ || record.reason == GuestGpuFatalReason::kNone) {
      return false;
    }
    u32 expected = 0;
    if (!fatal_.compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
      return false;
    }
    record_ = record;
    fatal_.store(2, std::memory_order_release);
    return true;
  }

  bool HasFatal() const noexcept { return fatal_.load(std::memory_order_acquire) != 0; }

  /**
   * False while the winning writer is publishing. HasFatal already returns true then, so launch
   * and exit policy never treat a partial record as success.
   */
  bool CopyFatal(GuestGpuFatalRecord& record) const noexcept {
    if (fatal_.load(std::memory_order_acquire) != 2) {
      return false;
    }
    record = record_;
    return true;
  }

  void PublishReady() noexcept {
    u32 expected = static_cast<u32>(GuestGpuReady::kPending);
    ready_.compare_exchange_strong(expected, static_cast<u32>(GuestGpuReady::kReady),
                                   std::memory_order_release);
  }

  GuestGpuReady ready() const noexcept {
    const auto readiness = static_cast<GuestGpuReady>(ready_.load(std::memory_order_acquire));
    if (HasFatal()) {
      return GuestGpuReady::kFailed;
    }
    return readiness;
  }

  bool CanResume() const noexcept { return !strict_ || ready() == GuestGpuReady::kReady; }

  bool WaitForReady(std::chrono::milliseconds timeout) {
    if (!strict_) {
      return true;
    }
    const auto start = std::chrono::steady_clock::now();
    while (ready() == GuestGpuReady::kPending) {
      if (std::chrono::steady_clock::now() - start >= timeout) {
        ReportFatal({GuestGpuFatalReason::kReadinessTimeout});
        return false;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return CanResume();
  }

  int ExitCode() const noexcept { return HasFatal() ? 1 : 0; }
  bool ClaimHostRelay() noexcept { return !host_relay_.exchange(true); }
  bool ClaimStopWatchdog() noexcept { return !stop_watchdog_.exchange(true); }
  GuestGpuMissingShaderCapture& missing_shader_capture() noexcept {
    return missing_shader_capture_;
  }

 private:
  static_assert(std::atomic<u32>::is_always_lock_free);
  const bool strict_;
  std::atomic<u32> fatal_{0};  // empty / publishing / published
  GuestGpuFatalRecord record_{};
  std::atomic<u32> ready_{static_cast<u32>(GuestGpuReady::kPending)};
  std::atomic<bool> host_relay_{false};
  std::atomic<bool> stop_watchdog_{false};
  GuestGpuMissingShaderCapture missing_shader_capture_;
};

/**
 * Each setup overload owns its own success boundary. The host relay must already be armed before
 * entering setup work or cleanup. Incomplete return and exception unwind latch failure before the
 * caller can destroy the GPU.
 */
class GuestGpuSetupGuard final {
 public:
  explicit GuestGpuSetupGuard(const std::shared_ptr<GuestGpuLifecycle>& lifecycle) noexcept
      : lifecycle_(lifecycle) {}
  GuestGpuSetupGuard(const GuestGpuSetupGuard&) = delete;
  GuestGpuSetupGuard& operator=(const GuestGpuSetupGuard&) = delete;
  ~GuestGpuSetupGuard() {
    if (lifecycle_ && !complete_) {
      lifecycle_->ReportFatal({GuestGpuFatalReason::kSetupFailed});
    }
  }
  void Complete() noexcept { complete_ = true; }

 private:
  std::shared_ptr<GuestGpuLifecycle> lifecycle_;
  bool complete_ = false;
};

/**
 * Heap owned by queued preload work and the host waiter independently, so destruction of the host
 * waiter cannot leave a dangling stack fence.
 */
struct GuestGpuCompletion final {
  std::atomic<u32> done{0};
  void Signal() noexcept { done.store(1, std::memory_order_release); }
  bool completed() const noexcept { return done.load(std::memory_order_acquire) != 0; }
};

struct GuestGpuCompletionGuard final {
  GuestGpuCompletion& completion;
  ~GuestGpuCompletionGuard() { completion.Signal(); }
};

/**
 * Host only injected clock policy. The real watchdog calls _Exit directly after this deadline; it
 * does not promise graceful subsystem cleanup.
 */
struct GuestGpuStopDeadline final {
  static constexpr u64 kGraceMilliseconds = 3000;
  bool started = false;
  u64 start_ms = 0;
  void Start(u64 now_ms) noexcept {
    if (!started) {
      started = true;
      start_ms = now_ms;
    }
  }
  bool Expired(u64 now_ms) const noexcept {
    return started && now_ms >= start_ms && now_ms - start_ms >= kGraceMilliseconds;
  }
};

inline constexpr auto kGuestGpuStartupTimeout = std::chrono::seconds(120);

/**
 * Host only deadline, started before synchronous or queued preload work. It retains no app or
 * driver pointer and only latches failure; the host relay owns shutdown.
 *
 * @return False on thread creation failure, before work may begin.
 */
inline bool StartGuestGpuCompletionDeadline(
    std::shared_ptr<GuestGpuLifecycle> lifecycle, std::shared_ptr<GuestGpuCompletion> completion,
    std::chrono::milliseconds timeout = kGuestGpuStartupTimeout) noexcept {
  if (!lifecycle || !completion) {
    return false;
  }
  if (!lifecycle->strict() || completion->completed()) {
    return true;
  }
  if (lifecycle->HasFatal()) {
    return false;
  }
  try {
    const auto start = std::chrono::steady_clock::now();
    std::thread([lifecycle, completion, timeout, start] {
      while (!completion->completed() && !lifecycle->HasFatal()) {
        if (std::chrono::steady_clock::now() - start >= timeout) {
          // Check completion once more at the deadline before failing closed.
          if (!completion->completed()) {
            lifecycle->ReportFatal({GuestGpuFatalReason::kPreloadFailed, 1});
          }
          return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }
    }).detach();
    return true;
  } catch (...) {
    lifecycle->ReportFatal({GuestGpuFatalReason::kPreloadFailed, 2});
    return false;
  }
}

/**
 * Host only. Not for GPU failure reporters. The watchdog owns only the lifecycle, never a driver,
 * app, module or renderer, and exits the process with the lifecycle's exit code after the grace.
 */
inline void ArmGuestGpuStopWatchdog(std::shared_ptr<GuestGpuLifecycle> lifecycle) noexcept {
  if (!lifecycle || !lifecycle->strict() || !lifecycle->ClaimStopWatchdog()) {
    return;
  }
  try {
    std::thread([lifecycle = std::move(lifecycle)] {
      const auto start = std::chrono::steady_clock::now();
      while (std::chrono::steady_clock::now() - start <
             std::chrono::milliseconds(GuestGpuStopDeadline::kGraceMilliseconds)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
      // No logging, subsystem calls, joins or app locks on this fallback path.
      std::_Exit(lifecycle->ExitCode());
    }).detach();
  } catch (...) {
    std::_Exit(1);
  }
}

/**
 * Host only. Starts the one relay thread that waits for a fatal record, arms the stop watchdog and
 * then runs on_fatal.
 *
 * @return False for a nonstrict lifecycle or when the thread cannot start; true when the relay
 *         runs or already ran.
 */
inline bool StartGuestGpuHostRelay(std::shared_ptr<GuestGpuLifecycle> lifecycle,
                                   std::function<void()> on_fatal) noexcept {
  if (!lifecycle || !lifecycle->strict()) {
    return false;
  }
  if (!lifecycle->ClaimHostRelay()) {
    return true;
  }
  try {
    std::thread([lifecycle, on_fatal = std::move(on_fatal)] {
      while (!lifecycle->HasFatal()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }
      // Arm before dispatch: even a stalled UI queue cannot defeat the deadline.
      ArmGuestGpuStopWatchdog(lifecycle);
      try {
        on_fatal();
      } catch (...) {
        lifecycle->ReportFatal({GuestGpuFatalReason::kHostRelayFailed});
        std::_Exit(1);
      }
    }).detach();
    return true;
  } catch (...) {
    lifecycle->ReportFatal({GuestGpuFatalReason::kHostRelayFailed});
    ArmGuestGpuStopWatchdog(lifecycle);
    return false;
  }
}

/**
 * Host only. Stops a strict process: arms the stop watchdog, exports the first missing shader
 * capture, logs the winning fatal record and exits with the lifecycle's exit code. Implemented in
 * rexgpu; the kernel never calls it.
 *
 * @param reason Latched first when not kNone.
 */
[[noreturn]] REX_GPU_API void StrictGuestGpuExit(
    std::shared_ptr<GuestGpuLifecycle> lifecycle,
    GuestGpuFatalReason reason = GuestGpuFatalReason::kNone) noexcept;

}  // namespace rex::gpu
