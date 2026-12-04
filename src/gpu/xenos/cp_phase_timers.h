/**
 * @file        gpu/xenos/cp_phase_timers.h
 * @brief       Command processor wall time attribution (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <rex/types.h>

#include "gpu/xenos/xenos_export.h"

/**
 * THP8 (380bead8): diagnostic only wall clock attribution for the command processor thread,
 * enabled by gpu.xenos.cp_phase_timers. Every call is made by that one thread, so the accumulator
 * is unsynchronized. Add takes host ticks, so thousands of sub microsecond spans convert once
 * without truncation.
 */
namespace rex::gpu::cp_phase_timers {

enum class Phase : u8 {
  kPrimary,
  kIssueDraw,
  kSwap,
  kPrefetch,
  kPrefetchHash,
  kPrefetchUpload,
  kFirstConsumerValidation,
  kDeferredExecute,
  kQueueAcquire,
  kQueueSubmit,
};

REX_GPU_XENOS_API void BeginWork(u64 tick);
REX_GPU_XENOS_API void Add(Phase phase, u64 ticks);

/**
 * Publishes and clears the interval right before the frame snapshot, so the swap, prefetch and
 * submit work of the frame lands in the row of the draws that consumed it.
 *
 * @param enabled The setting now; off clears without publishing, so an off/on cycle never
 *        publishes a partial interval.
 */
REX_GPU_XENOS_API void PublishBeforeFlip(u64 swap_tick, bool enabled);

}  // namespace rex::gpu::cp_phase_timers
