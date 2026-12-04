/**
 * @file        gpu/guest_gpu_lifecycle.cpp
 * @brief       Strict mode process stop of the guest GPU lifecycle (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include <rex/gpu/guest_gpu_lifecycle.h>

#include <cstdlib>

#include <rex/logging/logger.h>

#include "gpu/graphics_system.h"

namespace rex::gpu {

// THP8: the fork's ReXApp::StrictGpuExit (a38c1772, e32e664f), without the app: the watchdog is
// armed before any host work, the first missing shader capture is exported under it, and the
// process exits with the lifecycle's code. No joins or destructors run.
[[noreturn]] void StrictGuestGpuExit(std::shared_ptr<GuestGpuLifecycle> lifecycle,
                                     GuestGpuFatalReason reason) noexcept {
  try {
    if (!lifecycle || !lifecycle->strict()) {
      lifecycle = std::make_shared<GuestGpuLifecycle>(true);
    }
    if (reason != GuestGpuFatalReason::kNone) {
      lifecycle->ReportFatal({reason});
    }
    if (std::uncaught_exceptions()) {
      lifecycle->ReportFatal({GuestGpuFatalReason::kLaunchRejected});
    }
    ArmGuestGpuStopWatchdog(lifecycle);
    // Compare the actual winning fatal: an earlier unrelated failure may have won.
    GuestGpuFatalRecord capture_fatal;
    const bool have_capture_fatal = lifecycle->CopyFatal(capture_fatal);
    const auto capture_result = lifecycle->missing_shader_capture().ExportAfterWatchdog(
        true, have_capture_fatal ? &capture_fatal : nullptr);
    if (capture_result != GuestGpuMissingShaderExportResult::kDisabled &&
        capture_result != GuestGpuMissingShaderExportResult::kNoSnapshot) {
      REXGPU_INFO("strict-missing-shader-capture: version=1 export_result={} watchdog_armed=true",
                  static_cast<u32>(capture_result));
    }
    GuestGpuFatalRecord record;
    if (lifecycle->CopyFatal(record)) {
      REXGPU_ERROR(
          "Strict GPU stop: reason={} detail={} shader={:016X} modification={:016X} stage={}",
          static_cast<u32>(record.reason), record.detail, record.shader_hash, record.modification,
          record.stage);
    }
    REX_LOGGER().Flush();
    std::_Exit(lifecycle->ExitCode());
  } catch (...) {
    std::_Exit(1);
  }
}

}  // namespace rex::gpu
