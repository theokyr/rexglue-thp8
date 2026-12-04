/**
 * @file        gpu/xenos/xenos_settings.h
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <string>

#include <rex/setting.h>
#include <rex/types.h>

namespace rex::gpu {

/** The gpu.xenos settings. The Xenos graphics driver derives from it. */
class XenosSettings : public SettingOwner {
 public:
  REX_SETTING(bool, present_letterbox, true, "Keep the title's aspect ratio when presenting");
  REX_SETTING(i32, present_safe_area_x, 90, "Horizontal title safe area percent", Range{50, 100});
  REX_SETTING(i32, present_safe_area_y, 90, "Vertical title safe area percent", Range{50, 100});
  REX_SETTING(bool, present_dither, false, "Dither when presenting to an 8 bit swap chain");
  REX_SETTING(bool, present_allow_overscan_cutoff, false, "Allow cutting off overscan");
  REX_SETTING(std::string, readback_resolve, "none",
              "Controls CPU readback of render to texture resolve results",
              Allowed("none", "fast", "some", "full"));
  REX_SETTING(bool, readback_memexport, true,
              "Enable CPU readback of shader memexport writes. Keeps guest memory coherent and "
              "adds GPU and CPU sync cost");
  REX_SETTING(i32, query_occlusion_fake_sample_count, 1000,
              "Fake sample count for occlusion queries", Range{1, 100000});
  REX_SETTING(bool, allow_invalid_fetch_constants, false, "Allow invalid fetch constants");
  REX_SETTING(std::string, dump_shaders, "", "Path to dump shaders to");
  REX_SETTING(std::string, swap_post_effect, "none", "Swap post effect",
              Allowed("none", "fxaa", "fxaa_extreme"), kRestart);
  REX_SETTING(bool, store_shaders, true,
              "Keep compiled shaders on disk and load them on later runs to avoid stutter");
  REX_SETTING(bool, mrt_edram_used_range_clamp_to_min, true,
              "Clamp MRT EDRAM used range to minimum");
  REX_SETTING(bool, execute_unclipped_draw_vs_on_cpu_for_psi_render_backend, true,
              "Execute the unclipped draw vertex shader on the CPU for the pixel shader interlock "
              "render backend");
  REX_SETTING(i32, texture_cache_memory_limit_render_to_texture, 24,
              "Texture cache memory limit for render to texture (MB)", Range{1, 256}, kRestart);
  REX_SETTING(i32, texture_cache_memory_limit_soft, 384, "Soft texture cache memory limit (MB)",
              Range{64, 4096}, kRestart);
  REX_SETTING(i32, texture_cache_memory_limit_hard, 768, "Hard texture cache memory limit (MB)",
              Range{128, 8192}, kRestart);
  REX_SETTING(i32, texture_cache_memory_limit_soft_lifetime, 30,
              "Soft texture cache memory limit lifetime (seconds)", Range{1, 3600});
  REX_SETTING(bool, pre_mask_resolve_l2_block, true,
              "Mask scaled resolve L2 blocks to the write range before iterating");
  REX_SETTING(bool, force_convert_line_loops_to_strips, false,
              "Force convert line loops to strips");
  REX_SETTING(bool, force_convert_quad_lists_to_triangle_lists, false,
              "Force convert quad lists to triangle lists");
  REX_SETTING(bool, force_convert_triangle_fans_to_lists, false,
              "Force convert triangle fans to lists");
  REX_SETTING(i32, primitive_processor_cache_min_indices, 0,
              "Minimum indices for primitive processor cache", Range{0, 1000000});
  REX_SETTING(bool, half_pixel_offset, true, "Enable half pixel offset");
  REX_SETTING(bool, resolve_resolution_scale_fill_half_pixel_offset, true,
              "Fill half pixel offset during resolution scale resolve");
  REX_SETTING(bool, execute_unclipped_draw_vs_on_cpu, false,
              "Execute the unclipped draw vertex shader on the CPU");
  REX_SETTING(bool, execute_unclipped_draw_vs_on_cpu_with_scissor, false,
              "Execute the unclipped draw vertex shader on the CPU with scissor");
  REX_SETTING(bool, clear_memory_page_state, true,
              "Refresh the page valid state from GPU written memory at frame end. Turning it off "
              "lowers CPU cost but may break memory coherency");
  REX_SETTING(bool, occlusion_query_enable, true, "Enable host occlusion query handling");
  REX_SETTING(bool, readback_resolve_half_pixel_offset, false,
              "When draw resolution scaling is active, sample from the center of each scaled block "
              "during resolve readback downscale");
  REX_SETTING(bool, readback_memexport_fast, true,
              "Use fast double buffered memexport readback when possible, with automatic fallback "
              "to full synchronous readback");
  REX_SETTING(
      bool, async_shader_compilation, true,
      "Compile shaders and create pipelines asynchronously in background threads. This reduces "
      "stutter but may cause brief visual artifacts while pipelines are being prepared");
  REX_SETTING(bool, native_2x_msaa, true, "Enable native 2x MSAA");
  REX_SETTING(bool, depth_float24_round, false, "Round float24 depth values");
  REX_SETTING(bool, depth_float24_convert_in_pixel_shader, false,
              "Convert float24 depth in pixel shader");
  REX_SETTING(bool, depth_transfer_not_equal_test, true,
              "Use the not equal test for depth transfer");
  REX_SETTING(bool, gamma_render_target_as_unorm16, true,
              "Use R16G16B16A16_UNORM for gamma render targets (more accurate than sRGB)");
  REX_SETTING(bool, snorm16_render_target_full_range, true,
              "Use full range for SNORM16 render targets");
  REX_SETTING(bool, direct_host_resolve, true,
              "Resolve from host render targets to shared memory when possible");
  REX_SETTING(bool, texture_3d_to_2d, true, "Sample 3D textures as 2D textures");

  // THP8: fork GPU settings (were flat cvars; the flat names are aliases in
  // base/settings/aliases.cpp).
  REX_SETTING(bool, cp_fastpath, false,
              "Master switch for the command processor parse fastpath. Latched once per "
              "primary-buffer batch; off = the stock packet loop.");
  REX_SETTING(bool, cp_fastpath_reg_info, true,
              "Fastpath sub-lever: answer the unknown-register check from a bitmap instead of the "
              "3434-case RegisterFile::GetRegisterInfo switch (requires gpu_cp_fastpath)");
  REX_SETTING(bool, cp_fastpath_bulk_regs, true,
              "Fastpath sub-lever: write runs of side-effect-free registers with one "
              "byte-swapping copy instead of one WriteRegister call each (requires "
              "gpu_cp_fastpath)");
  REX_SETTING(bool, cp_fastpath_type0_constant_ranges, true,
              "Fastpath sub-lever: route sequential type-0 shader-constant packets through the "
              "backend range writer instead of one virtual register write per dword (requires "
              "gpu_cp_fastpath)");
  REX_SETTING(bool, cp_fastpath_stats, false,
              "Log a 1 Hz packet/register mix line from the command processor parse loop. Works "
              "with the fastpath on or off; the A/B instrument for it.");
  REX_SETTING(std::string, shader_pack_missing_capture_dir, "",
              "Strict-only first missing shader capture in a NEW private directory; empty "
              "disables, no translation fallback, host export is watchdog-bounded");
  REX_SETTING(bool, watch_rearm_oracle, false,
              "MEASUREMENT ONLY - skip re-arming the GPU write watch in MakeRangeValid. Renders "
              "stale geometry by design; exists to bound what a write-watch redesign could "
              "recover before one is built");
  REX_SETTING(bool, native_residency, false,
              "Make draw vertex/index data resident by copying it from guest memory instead of "
              "page-watching it. Latched once per frame at swap.");
  REX_SETTING(bool, native_index, true,
              "Use the native residency path for index buffers (requires gpu_native_residency)");
  REX_SETTING(bool, native_vertex, true,
              "Use the native residency path for vertex buffers (requires gpu_native_residency)");
  REX_SETTING(bool, native_dedup, true,
              "Skip native uploads whose range fingerprint is unchanged since the last frame that "
              "referenced it (off = hash and copy on every request)");
  REX_SETTING(bool, native_verify, false,
              "Re-hash native ranges on a dedup hit and warn plus re-upload on a mismatch "
              "(intra-frame rewrite oracle, expensive)");
  REX_SETTING(bool, native_prefetch, false,
              "EXPERIMENTAL - upload last frame's vertex working set at the next swap so transfer "
              "barriers land before the render pass. Every range is fingerprinted again before "
              "its first draw.");
  REX_SETTING(bool, native_prefetch_reuse, false,
              "EXPERIMENTAL - when frame-ahead prefetch finds an unchanged range that is still "
              "resident, keep the existing upload instead of copying it again. The first draw "
              "still fingerprints the guest bytes again.");
  REX_SETTING(bool, native_prefetch_deferred_revalidate, false,
              "EXPERIMENTAL - retain the prior prefetch upload without hashing at swap, then "
              "validate once at first use. An exact hash adopts intervening guest-backed buffer "
              "writes instead of uploading again.");
  REX_SETTING(bool, native_prefetch_hash_async, false,
              "EXPERIMENTAL - hash the frame-ahead vertex snapshot on a helper thread and join "
              "before the first draw. First-consumer validation remains mandatory.");
  REX_SETTING(bool, native_prefetch_hash_early, false,
              "EXPERIMENTAL - fingerprint the frame's vertex working set in two waves instead of "
              "one. After gpu_native_prefetch_hash_early_draw draws the ranges recorded so far "
              "are handed to the hash helper, and only the remainder is posted at swap. The "
              "frame-ahead job used to be posted at swap with about 818 us of cover for 1,490 us "
              "of work, so the first draw of the next frame idled ~672 us joining it. Nothing is "
              "skipped: every range is still fingerprinted exactly once before the "
              "reuse-or-upload decision, and mandatory first-consumer validation is untouched.");
  REX_SETTING(bool, native_prefetch_hash_early_cost, false,
              "DIAGNOSTIC ONLY - once the frame has issued gpu_native_prefetch_hash_early_draw "
              "draws, post a throwaway fingerprint job over the ranges recorded so far and "
              "discard the result. Nothing the guest can see moves and the swap-time job runs "
              "unchanged; this prices only the one risk in publishing the snapshot hash early - "
              "the helper's stream running against the command processor's working set for most "
              "of the draw phase rather than around swap.");
  REX_SETTING(u32, native_prefetch_hash_early_draw, 1800,
              "Draws issued in the frame before gpu_native_prefetch_hash_early_cost posts its "
              "throwaway job. Ignored unless that flag is set.");
  REX_SETTING(bool, native_range_head_prefetch, false,
              "EXPERIMENTAL - issue non-temporal read hints for the first eight cache lines of a "
              "valid native vertex range before residency bookkeeping, so a later inline "
              "fingerprint can overlap its memory latency");
  REX_SETTING(bool, native_validate_speculative, false,
              "EXPERIMENTAL - fingerprint prefetched ranges for first-consumer validation on a "
              "helper thread that replays the previous frame's consumption order, capped a few "
              "entries ahead of the command processor. Any range mismatch or not-yet-ready slot "
              "hashes inline exactly as before, and validation is never skipped.");
  REX_SETTING(bool, cp_drain_census, false,
              "DIAGNOSTIC - count packets that would force a two-stage command processor to drain "
              "its queue, and the run length of draws between them. Drain frequency bounds "
              "achievable overlap; short runs mean there is no pipeline to build. Read-only.");
  REX_SETTING(bool, cp_regread_census, false,
              "DIAGNOSTIC - record which distinct registers the issue stage reads, to size the "
              "per-draw snapshot a two-stage command processor would owe. Engagement census; "
              "perturbs the measured thread and is never a timing arm.");
  REX_SETTING(bool, cp_pipeline, false,
              "Two-stage command processor: the worker thread parses packets and writes its own "
              "register file, and a second thread applies the per-draw register delta and runs "
              "the draw, resolve and swap hooks in order. Every packet that observes GPU progress "
              "drains the queue first, so guest-visible ordering is unchanged.");
  REX_SETTING(bool, cp_delta_census, false,
              "DIAGNOSTIC - report the size of the per-draw register delta the two-stage command "
              "processor hands across its boundary: distinct registers, coalesced runs and bytes "
              "per draw. Costs one counter add per draw and is safe to leave on during engagement "
              "runs.");
  REX_SETTING(u32, cp_pipeline_ring_log2, 20,
              "log2 of the two-stage command processor's queue size in 32-bit words (20 = 4 MiB). "
              "Must be large enough for one inline shader load plus a batch of draws.");
  REX_SETTING(u32, cp_pipeline_consumer_spin_us, 10,
              "Microseconds the issue stage spins before parking on an empty queue. Covers the "
              "producer's post-drain restart so a drain costs one wake, not two. 0 parks "
              "immediately.");
  REX_SETTING(u32, cp_pipeline_batch, 4,
              "Draws the parse stage buffers before publishing them to the issue stage. Every "
              "drain empties the queue, so this is also how long the issue stage waits to restart "
              "afterwards: measured at 32 draws it cost 2 ms a frame of issue-stage idle. "
              "Publishing is a single store unless the consumer has parked, which it rarely has.");
  REX_SETTING(u32, cp_pipeline_drain_spin_us, 30,
              "Microseconds the parse stage spins after being woken early out of a drain, waiting "
              "for the queue to finish emptying. This is the one place a spin is justified, and "
              "it is still charged to the package power budget the GPU shares.");
  REX_SETTING(bool, cp_pipeline_swap_drain, true,
              "Wait for the issue stage to finish presenting before the parse stage returns from "
              "the swap packet. On means the parse stage waits exactly where the single-threaded "
              "command processor waited. Off lets it start the next frame during presentation, "
              "which changes how far ahead the guest may run and is therefore a pacing change, "
              "not just a speed one.");
  REX_SETTING(u32, cp_pipeline_early_wake_words, 512,
              "Queue words still outstanding when the issue stage wakes the parse stage out of a "
              "drain. Large enough to cover a futex wake, so the parse stage is spinning and "
              "ready the moment the queue empties; small enough that the spin is short. 0 "
              "disables the early wake and the drain ends with a wake the issue stage waits "
              "through.");
  REX_SETTING(bool, cp_pipeline_timers, false,
              "DIAGNOSTIC ONLY - time the per-run delta apply and each IssueDraw on the issue "
              "stage. Two clock reads per register run is about 2 ms a frame on this title, so "
              "this is an attribution arm and never a timing one. gpu_cp_delta_census alone stays "
              "cheap.");
  REX_SETTING(u32, cp_pipeline_run_gap, 64,
              "Registers of clean gap the per-draw delta will copy across rather than split into "
              "two runs. A clean register holds the same value on both sides already, so widening "
              "a run is always safe; the trade is extra bytes against fewer memcpys and fewer "
              "invalidation range tests. 0 splits at every gap.");
  REX_SETTING(u32, cp_pipeline_producer_spin_us, 5,
              "Microseconds the parse stage spins at a drain or a full queue before parking. 0 "
              "parks immediately.");
  REX_SETTING(bool, cp_snapshot_cost, false,
              "DIAGNOSTIC - per draw, copy the register state a two-stage command processor would "
              "snapshot at its parse/issue boundary and discard it. Measures the boundary cost "
              "before the pipeline is built; changes no rendering decision.");
  REX_SETTING(u32, native_hash_max_bytes, 16777216,
              "Ranges larger than this take the emulated path instead of being hashed and copied");
  REX_SETTING(u32, native_hash_min_bytes, 0,
              "Ranges smaller than this are copied every frame instead of being fingerprinted (0 "
              "= fingerprint everything; above gpu_native_hash_max_bytes = never fingerprint)");
  REX_SETTING(bool, native_stats, false,
              "Collect and log native-residency telemetry: per-frame CP drain, unique vertex "
              "bytes, shared page overlaps, resolve destinations");
  REX_SETTING(bool, cp_draw_phase_timers, false,
              "DIAGNOSTIC ONLY - attribute IssueDraw's own time to its stages: shader analysis, "
              "submission, primitive processing, shader translation, texture and sampler setup, "
              "render-target update, pipeline configuration, binding update and the recorded "
              "draw. IssueDraw is 85% of a command processor that is 95.5% of the frame, and the "
              "flat profile only says the cost is diffuse; this says which stage owns it. One "
              "clock read per stage per draw, so about a millisecond of perturbation - an "
              "attribution arm, never a timing one.");
  REX_SETTING(bool, cp_phase_timers, false,
              "DIAGNOSTIC ONLY - attribute command-processor wall time to primary parsing, draws, "
              "prefetch, validation, deferred replay and queue submit. Adds clock reads to hot "
              "paths and may perturb performance.");
  REX_SETTING(bool, native_suppress_draws, false,
              "Diagnostic only: drop every draw at the top of IssueDraw to measure the frame rate "
              "ceiling of the command processor. Output is garbage.");
  REX_SETTING(bool, texture_key_compact_hash, false,
              "Use a fixed two-word mixer for exact texture cache keys", kRestart);
  REX_SETTING(bool, texture_flat_index, false,
              "Use a flat secondary index for exact texture cache lookups", kRestart);
  REX_SETTING(bool, texture_flat_index_stats, false,
              "Log flat texture index engagement every 120 frames", kRestart);
  REX_SETTING(i32, presenter_ui_tick_hz, 0,
              "Limit Linux UI-thread paints per second (0 disables the limit)", Range{0, 1000});

 protected:
  XenosSettings() : SettingOwner("gpu.xenos") {}
};

}  // namespace rex::gpu
