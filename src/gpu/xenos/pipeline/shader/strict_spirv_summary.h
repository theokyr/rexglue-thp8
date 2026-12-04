/**
 * @file        gpu/xenos/pipeline/shader/strict_spirv_summary.h
 * @brief       Bounded strict SPIR-V summary publication gate (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <cstdint>

#include <rex/types.h>

namespace rex::gpu {

// Serialized command-processor use only. Publication is a bounded cumulative
// prefix, not completion. Shutdown reporting deliberately bypasses this gate.
// The injected monotonic clock is read only at the first submission and every
// 60th submission thereafter, and never after the publication budget is spent.
class StrictSpirvSummaryGate final {
 public:
  static constexpr u32 kMaximumReports = 128;
  static constexpr u64 kMinimumIntervalMilliseconds = 1000;

  template <typename ReadMilliseconds>
  bool OnSubmission(ReadMilliseconds&& read_milliseconds) {
    if (reports_ == kMaximumReports)
      return false;
    const bool first = !submission_seen_;
    submission_seen_ = true;
    if (++submission_phase_ == 60)
      submission_phase_ = 0;
    if (!first && submission_phase_ != 0)
      return false;
    const u64 now = read_milliseconds();
    if (reports_ &&
        (now < last_report_ms_ || now - last_report_ms_ < kMinimumIntervalMilliseconds)) {
      return false;
    }
    last_report_ms_ = now;
    ++reports_;
    return true;
  }

  u32 reports() const noexcept { return reports_; }

 private:
  bool submission_seen_ = false;
  u32 submission_phase_ = 0;
  u32 reports_ = 0;
  u64 last_report_ms_ = 0;
};

}  // namespace rex::gpu
