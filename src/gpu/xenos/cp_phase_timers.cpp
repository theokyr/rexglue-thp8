/**
 * @file        gpu/xenos/cp_phase_timers.cpp
 * @brief       Command processor wall time attribution (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "gpu/xenos/cp_phase_timers.h"

#include <rex/chrono.h>
#include <rex/platform/perf.h>

namespace rex::gpu::cp_phase_timers {

namespace {

struct State {
  u64 work_start_tick = 0;
  u64 primary_ticks = 0;
  u64 issue_draw_ticks = 0;
  u64 swap_ticks = 0;
  u64 prefetch_ticks = 0;
  u64 prefetch_hash_ticks = 0;
  u64 prefetch_upload_ticks = 0;
  u64 first_consumer_validation_ticks = 0;
  u64 deferred_execute_ticks = 0;
  u64 queue_acquire_ticks = 0;
  u64 queue_submit_ticks = 0;
  u64 sample = 0;
};

State& GetState() {
  static State state;
  return state;
}

[[maybe_unused]] i64 TicksToUs(u64 ticks, u64 frequency) {
  return frequency ? static_cast<i64>(ticks * 1000000 / frequency) : 0;
}

}  // namespace

void BeginWork(u64 tick) {
  State& state = GetState();
  if (!state.work_start_tick) {
    state.work_start_tick = tick;
  }
}

void Add(Phase phase, u64 ticks) {
  State& state = GetState();
  switch (phase) {
    case Phase::kPrimary:
      state.primary_ticks += ticks;
      break;
    case Phase::kIssueDraw:
      state.issue_draw_ticks += ticks;
      break;
    case Phase::kSwap:
      state.swap_ticks += ticks;
      break;
    case Phase::kPrefetch:
      state.prefetch_ticks += ticks;
      break;
    case Phase::kPrefetchHash:
      state.prefetch_hash_ticks += ticks;
      break;
    case Phase::kPrefetchUpload:
      state.prefetch_upload_ticks += ticks;
      break;
    case Phase::kFirstConsumerValidation:
      state.first_consumer_validation_ticks += ticks;
      break;
    case Phase::kDeferredExecute:
      state.deferred_execute_ticks += ticks;
      break;
    case Phase::kQueueAcquire:
      state.queue_acquire_ticks += ticks;
      break;
    case Phase::kQueueSubmit:
      state.queue_submit_ticks += ticks;
      break;
  }
}

void PublishBeforeFlip(u64 swap_tick, bool enabled) {
  State& state = GetState();
  const u64 sample = state.sample;
  if (!enabled) {
    state = State{};
    state.sample = sample;
    return;
  }

  [[maybe_unused]] const u64 frequency = Clock::GetHostTickFrequency();
  [[maybe_unused]] const u64 work_ticks = state.work_start_tick && swap_tick >= state.work_start_tick
                             ? swap_tick - state.work_start_tick
                             : 0;
  // Primary buffer wall time minus time inside the driver IssueDraw, not a claim that every
  // remaining packet is pure parser overhead.
  [[maybe_unused]] const u64 packet_non_draw_ticks =
      state.primary_ticks > state.issue_draw_ticks ? state.primary_ticks - state.issue_draw_ticks
                                                   : 0;
  ++state.sample;
  REX_PERF_SET("cp_phase_sample", static_cast<i64>(state.sample));
  REX_PERF_SET("cp_work_us", TicksToUs(work_ticks, frequency));
  REX_PERF_SET("cp_primary_us", TicksToUs(state.primary_ticks, frequency));
  REX_PERF_SET("cp_issue_draw_us", TicksToUs(state.issue_draw_ticks, frequency));
  REX_PERF_SET("cp_packet_non_draw_us", TicksToUs(packet_non_draw_ticks, frequency));
  REX_PERF_SET("cp_swap_us", TicksToUs(state.swap_ticks, frequency));
  REX_PERF_SET("cp_prefetch_us", TicksToUs(state.prefetch_ticks, frequency));
  REX_PERF_SET("cp_prefetch_hash_us", TicksToUs(state.prefetch_hash_ticks, frequency));
  REX_PERF_SET("cp_prefetch_upload_us", TicksToUs(state.prefetch_upload_ticks, frequency));
  REX_PERF_SET("cp_first_consumer_validation_us",
               TicksToUs(state.first_consumer_validation_ticks, frequency));
  REX_PERF_SET("cp_deferred_execute_us", TicksToUs(state.deferred_execute_ticks, frequency));
  REX_PERF_SET("cp_queue_acquire_us", TicksToUs(state.queue_acquire_ticks, frequency));
  REX_PERF_SET("cp_queue_submit_us", TicksToUs(state.queue_submit_ticks, frequency));

  const u64 published_sample = state.sample;
  state = State{};
  state.sample = published_sample;
}

}  // namespace rex::gpu::cp_phase_timers
