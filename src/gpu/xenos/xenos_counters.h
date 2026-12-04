/**
 * @file        gpu/xenos/xenos_counters.h
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <array>

#include <rex/logging/log_category.h>
#include <rex/platform/perf.h>

namespace rex::gpu {

/** THP8: the fork's GPU counters, all accumulators, in the fork's CounterId order. */
inline constexpr std::array<const char*, 74> kThp8XenosCounters = {
    "native_draws",
    "native_fallback_draws",
    "native_bytes_hashed",
    "native_bytes_uploaded",
    "native_unique_vertex_bytes",
    "native_index_bytes",
    "make_range_valid_calls",
    "watch_rearms",
    "request_range_vertex_bytes",
    "request_range_texture_bytes",
    "shared_page_overlaps",
    "cp_drain_us",
    "stale_protect_recoveries",
    "native_seq_evictions",
    "gpu_frame_us",
    "memexport_draws",
    "memexport_unresolved",
    "render_pass_begins",
    "vk_pipeline_barriers",
    "native_prefetch_ranges",
    "native_prefetch_hits",
    "native_prefetch_misses",
    "texture_descriptor_set_adjacent_reuse_lookups",
    "texture_descriptor_set_adjacent_reuse_hits",
    "texture_descriptor_set_adjacent_reuse_misses",
    "texture_descriptor_set_adjacent_identity_fastpath_hits",
    "texture_descriptor_set_adjacent_bound_state_reuse_hits",
    "presenter_ui_paints",
    "presenter_paint_pipeline_creates",
    "presenter_paint_submission_waits",
    "cp_phase_sample",
    "cp_work_us",
    "cp_primary_us",
    "cp_issue_draw_us",
    "cp_packet_non_draw_us",
    "cp_swap_us",
    "cp_prefetch_us",
    "cp_prefetch_hash_us",
    "cp_prefetch_upload_us",
    "cp_first_consumer_validation_us",
    "cp_deferred_execute_us",
    "cp_queue_acquire_us",
    "cp_queue_submit_us",
    "native_bytes_hashed_offthread",
    "native_prefetch_hash_async_jobs",
    "native_prefetch_hash_async_us",
    "native_prefetch_hash_async_wait_us",
    "native_speculative_validation_hits",
    "native_speculative_validation_misses",
    "native_speculative_validation_mispredicts",
    "cp_snapshot_cost_draws",
    "deferred_submit_async_jobs",
    "deferred_submit_async_execute_us",
    "deferred_submit_async_queue_us",
    "deferred_submit_async_wait_us",
    "cp_pipeline_draws",
    "cp_pipeline_batches",
    "cp_pipeline_drains",
    "cp_pipeline_consumer_parks",
    "cp_pipeline_producer_parks",
    "cp_pipeline_consumer_wait_us",
    "cp_pipeline_producer_wait_us",
    "cp_pipeline_delta_words",
    "cp_pipeline_delta_runs",
    "cp_pipeline_rare_drains",
    "cp_pipeline_wait_polls",
    "cp_pipeline_wait_drains",
    "native_prefetch_hash_early_jobs",
    "native_bytes_hashed_early",
    "native_prefetch_hash_early_us",
    "native_prefetch_hash_early_wait_us",
    "native_prefetch_early_adopted",
    "constant_descriptor_set_updates",
    "constant_descriptor_writes",
};

/**
 * THP8: registers the fork's GPU counters after the SDK's, append-only, so the CSV columns keep
 * the fork's relative order (APPEND-ONLY RULE: new names go at the end of kThp8XenosCounters).
 */
inline void RegisterThp8XenosCounters() {
  for (const char* name : kThp8XenosCounters) {
    if (auto counter = platform::RegisterCounter(name); !counter) {
      REXGPU_WARN("{}", counter.error().message);
    }
  }
}

/**
 * Registers the Xenos driver counters. Repeated calls change nothing. A counter that does not fit
 * the table logs a warning and is left out.
 */
inline void RegisterXenosCounters() {
  constexpr std::array<const char*, 7> kNames = {
      "draw_calls",
      "command_buffer_stalls",
      "vertices_processed",
      "texture_cache_hits",
      "texture_cache_misses",
      "pipeline_cache_hits",
      "pipeline_cache_misses",
  };
  for (const char* name : kNames) {
    if (auto counter = platform::RegisterCounter(name); !counter) {
      REXGPU_WARN("{}", counter.error().message);
    }
  }
  RegisterThp8XenosCounters();
}

}  // namespace rex::gpu
