/**
 * @file        rex/gpu/guest_gpu_missing_shader.h
 * @brief       Strict mode first missing shader capture (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

// THP8: fork e32e664f (0092-strict-missing-shader-capture).

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

#include <rex/platform.h>
#include <rex/types.h>

namespace rex::gpu {
struct GuestGpuFatalRecord;

struct GuestGpuMissingShaderConfig {
  std::string directory, canonical_profile, pack_sha256, profile_sha256, media_sha256, sdk_identity;
};
enum class GuestGpuMissingShaderConfigureResult : u32 {
  kDisabled,
  kConfigured,
  kInvalidConfig,
  kDirectoryFailure,
  kAllocationFailure,
  kAlreadyConfigured,
  kUnsupportedPlatform,
};
enum class GuestGpuMissingShaderCaptureResult : u32 {
  kDisabled,
  kCaptured,
  kAlreadyCaptured,
  kEmptySource,
  kOversize,
  kUnsupportedStage,
};
enum class GuestGpuMissingShaderExportResult : u32 {
  kDisabled,
  kNoSnapshot,
  kNotReady,
  kWatchdogNotArmed,
  kAlreadyAttempted,
  kExported,
  kSuperseded,
  kRejectedCapture,
  kSourceHashMismatch,
  kIoFailure,
};
struct GuestGpuMissingShaderSnapshot {
  GuestGpuMissingShaderCaptureResult status = GuestGpuMissingShaderCaptureResult::kDisabled;
  u32 stage = 0;
  u64 modification = 0, guest_be_xxh3_64 = 0, word_count = 0;
  // Immutable mailbox-owned bytes. Valid until this lifecycle is destroyed;
  // never points into a plugin, Shader object or caller-owned storage.
  std::span<const u8> source_le;
};

// Runtime-owned single-writer mailbox. Configure is owner/startup-only, before
// any shader work: copies all provenance and preallocates the entire capacity.
// TryCapture is bounded, allocation/disk/mutex/wait/callback-free, and release
// publishes before the caller invokes the unchanged strict fatal mechanism.
class REX_GPU_API GuestGpuMissingShaderCapture final {
 public:
  static constexpr size_t kMaxSourceBytes = 1024 * 1024;
  static constexpr size_t kMaxProfileBytes = 64 * 1024;
  GuestGpuMissingShaderCapture() noexcept = default;
  ~GuestGpuMissingShaderCapture();
  GuestGpuMissingShaderCapture(const GuestGpuMissingShaderCapture&) = delete;
  GuestGpuMissingShaderCapture& operator=(const GuestGpuMissingShaderCapture&) = delete;
  GuestGpuMissingShaderConfigureResult Configure(const GuestGpuMissingShaderConfig&) noexcept;
  GuestGpuMissingShaderCaptureResult TryCapture(std::span<const u32> native_words, u32 stage,
                                                u64 modification, u64 guest_be_xxh3_64) noexcept;
  bool CopySnapshot(GuestGpuMissingShaderSnapshot&) const noexcept;
  // HOST ONLY, after the existing stop watchdog has been armed. Disk may block:
  // the process watchdog, not this exporter, supplies the three-second bound.
  // No fallback/cleanup/retry is promised. Receipt is last; any failure may
  // leave a private incomplete directory. Never remove/reopen paths on error.
  GuestGpuMissingShaderExportResult ExportAfterWatchdog(
      bool watchdog_armed, const GuestGpuFatalRecord* winning_fatal) noexcept;

 private:
  struct Impl;
  static_assert(std::atomic<u32>::is_always_lock_free);
  static_assert(std::atomic<Impl*>::is_always_lock_free);
  std::atomic<u32> configure_claim_{0};
  std::atomic<Impl*> impl_{nullptr};  // owned; release-published once at startup
};
}  // namespace rex::gpu
