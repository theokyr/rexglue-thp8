/**
 * @file        gpu/xenos/host/vulkan/vulkan_settings.h
 * @brief       Settings of the Vulkan driver
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <string>

#include <rex/platform.h>
#include <rex/console_command.h>
#include <rex/setting.h>

#include "gpu/xenos/draw_census.h"
#include <rex/types.h>

namespace rex::gpu::vulkan {

/** The Vulkan graphics driver owns one. */
class VulkanSettings : public SettingOwner {
 public:
  VulkanSettings() : SettingOwner("gpu.vulkan") {}

  REX_SETTING(i32, device, -1, "Physical device index, -1 selects automatically", Range{-1, 15},
              kStartupOnly);
  REX_SETTING(bool, readback_resolve, false, "Read render to texture results on the CPU");
  REX_SETTING(bool, readback_memexport, false,
              "Read data written by memory export in shaders on the CPU");
  REX_SETTING(bool, async_skip_incomplete_frames, true,
              "When async shader compilation is enabled, skip presenting frames that used "
              "placeholder pipelines to avoid visible flashing");
  REX_SETTING(bool, submit_on_primary_buffer_end, true,
              "Submit command buffer when PM4 primary buffer ends");
  REX_SETTING(bool, dynamic_rendering, true,
              "Use VK_KHR_dynamic_rendering when the device supports it, render passes otherwise");
  REX_SETTING(i32, pipeline_creation_threads, -1,
              "Number of pipeline creation threads for async pipeline creation, -1 for auto",
              Range{-1, 32}, kRestart);
  REX_SETTING(bool, tessellation_wireframe, false, "Render tessellation as wireframe");
  REX_SETTING(bool, force_expand_point_sprites_in_vs, false,
              "Force point sprite expansion in the vertex shader, even when geometry shaders are "
              "available",
              kStartupOnly);
  REX_SETTING(bool, force_expand_rectangle_lists_in_vs, false,
              "Force rectangle list expansion in the vertex shader, even when geometry shaders "
              "are available",
              kStartupOnly);
  REX_SETTING(bool, force_convert_quad_lists_to_triangle_lists, false,
              "Force quad list conversion to triangle lists in primitive processing, even when "
              "geometry shaders are available",
              kStartupOnly);
  REX_SETTING(std::string, render_target_path, "", "Render target implementation path",
              kStartupOnly);
  REX_SETTING(bool, sparse_shared_memory, true, "Use sparse shared memory", kRestart);
  REX_SETTING(bool, cube_map_edge_filtering_off, false,
              "Sample cube maps without edge filtering across faces");
  REX_SETTING(bool, require_geometry_shader, !REX_PLATFORM_MAC,
              "Require geometryShader support, disable to allow the fallback primitive emulation "
              "paths",
              kStartupOnly);
  REX_SETTING(bool, require_fill_mode_non_solid, !REX_PLATFORM_MAC,
              "Require fillModeNonSolid support, disable to allow the fallback to solid fill for "
              "line and point polygon modes",
              kStartupOnly);
  REX_SETTING(bool, log_debug_messages, true, "Log Vulkan debug messages");
  REX_SETTING(bool, render_pass_clear, true, "Clear render pass during presentation");
  REX_SETTING(bool, allow_present_mode_immediate, true, "Allow immediate present mode (no vsync)");
  REX_SETTING(bool, allow_present_mode_mailbox, true,
              "Allow mailbox present mode (triple buffering)");
  REX_SETTING(bool, allow_present_mode_fifo_relaxed, true, "Allow FIFO relaxed present mode");
  REX_SETTING(bool, validation, false, "Enable Vulkan validation layers", kStartupOnly);
  REX_SETTING(bool, prefer_geometry_shader, true,
              "Prefer physical devices supporting geometryShader when selecting automatically",
              kStartupOnly);
  REX_SETTING(bool, prefer_fragment_stores_and_atomics, true,
              "Prefer physical devices supporting fragmentStoresAndAtomics when selecting "
              "automatically",
              kStartupOnly);
  REX_SETTING(bool, prefer_vertex_pipeline_stores_and_atomics, true,
              "Prefer physical devices supporting vertexPipelineStoresAndAtomics when selecting "
              "automatically",
              kStartupOnly);
  REX_SETTING(bool, prefer_fill_mode_non_solid, true,
              "Prefer physical devices supporting fillModeNonSolid when selecting automatically",
              kStartupOnly);
  // THP8: fork GPU settings (were flat cvars; the flat names are aliases in
  // base/settings/aliases.cpp).
  REX_SETTING(bool, timestamp_queries, false,
              "Measure GPU time per frame with a pair of Vulkan timestamp queries and publish it "
              "as the gpu_frame_us counter. Every other counter here is CPU-side, which on an APU "
              "is only half the picture.");
  REX_SETTING(bool, shader_load_census, false,
              "Diagnostic only: log each unique guest shader-load address and hash");
  REX_SETTING(bool, thp8_clothing_constants_log, false,
              "DIAGNOSTIC - THP8: log the skater clothing pair's light, shadow and world "
              "constants when they change");
  REX_SETTING(bool, thp8_7373_variant_trace, false,
              "DIAGNOSTIC - log exact THP8 arm draw pixel-shader modifications");
  REX_SETTING(bool, vertex_payload_probe, false,
              "Diagnostic only: observe bounded existing vertex upload staging bytes");
  REX_SETTING(bool, retained_clear_payload_probe, false,
              "EXPERIMENTAL - retain 64 exact clear staging windows with buffer write proof");
  REX_SETTING(bool, retained_clear_payload_census, false,
              "Diagnostic only: classify retained clear cache misses and publication events");
  REX_SETTING(bool, retained_clear_payload_history, false,
              "Diagnostic only: retain bounded exact eviction metadata; requires clear census");
  REX_SETTING(bool, retained_clear_payload_capacity_256, false,
              "EXPERIMENTAL - retain 256 instead of 64 clear registrations with unchanged proof");
  REX_SETTING(bool, retained_clear_payload_indexed_uploads, false,
              "EXPERIMENTAL - indexed staging-window scans; requires clear capacity256");
  REX_SETTING(bool, sampler_set_reuse, false,
              "EXPERIMENTAL - reuse an identical adjacent sampler set within a submission");
  REX_SETTING(bool, texture_descriptor_set_adjacent_reuse, false,
              "EXPERIMENTAL - reuse the immediately preceding exact texture/sampler descriptor "
              "set");
  REX_SETTING(bool, texture_descriptor_set_adjacent_identity_fastpath, false,
              "EXPERIMENTAL - prove adjacent descriptor reuse from existing binding identities");
  REX_SETTING(bool, texture_descriptor_set_adjacent_bound_state_reuse, false,
              "EXPERIMENTAL - preserve an already-bound descriptor set proven by adjacent "
              "identities");
  REX_SETTING(bool, deferred_submit_async, false,
              "EXPERIMENTAL - replay deferred Vulkan commands and submit them on a helper thread");
  REX_SETTING(bool, constants_descriptor_write_merge, false,
              "EXPERIMENTAL - merge the five guest constant-buffer descriptor writes");
  REX_SETTING(bool, rt_state_census, false,
              "DIAGNOSTIC - classify adjacent draws by render-target state writes and identity");
  REX_SETTING(bool, rt_state_reuse, false,
              "EXPERIMENTAL - reuse unchanged render-target state across adjacent draws");
  REX_SETTING(bool, surface_pitch_census, false,
              "DIAGNOSTIC - report the draw share of each RB_SURFACE_INFO pitch once");
  REX_SETTING(bool, cp_descriptor_cost, false,
              "DIAGNOSTIC - duplicate each constants descriptor allocation and update");
  REX_SETTING(bool, constants_dynamic_offsets, false,
              "EXPERIMENTAL - keep constants descriptors stable and bind per-draw offsets "
              "dynamically");
  REX_SETTING(std::string, census_dir, "", "Directory for draw census captures");
  REX_SETTING(std::string, census_tag, "", "Build identifier stored in draw census headers");
  REX_SETTING(i32, census_capacity_draws, 4096, "Maximum draw records in one draw census capture");
  REX_SETTING(i32, census_sequence_frames, 1,
              "Consecutive frames written by one draw census capture request (1-8)");
  REX_SETTING(std::string, shader_pack_path, "",
              "Strict owner-qualified shader pack archive; requires external archive and SDK "
              "receipt pins");
  REX_SETTING(std::string, shader_pack_sha256, "",
              "Strict shader pack archive SHA-256, supplied by owner qualification");
  REX_SETTING(std::string, shader_pack_sdk_identity, "",
              "Externally qualified SDK compiler receipt identity; not derived from the archive");
  REX_SETTING(std::string, shader_profile_output, "",
              "Exclusive private runtime SPIR-V profile output file (empty disables; requires "
              "external SDK/compiler receipt)");
  REX_SETTING(bool, native_attachment_tail, false,
              "DIAGNOSTIC - reference after UI tail at first attachment-inert point draw");
  REX_SETTING(bool, native_sky_tail_readback, false,
              "DIAGNOSTIC - paired guest attachments around the THP8 fog and atmosphere tail");
  REX_SETTING(u32, native_sky_tail_min_frame, 0,
              "DIAGNOSTIC - earliest frame eligible for the THP8 sky-tail capture");
  REX_SETTING(bool, thp8_7201_attachment_readback, false,
              "DIAGNOSTIC - paired guest attachments around one exact 7201/EE86 draw");
  REX_SETTING(u32, thp8_7201_attachment_min_frame, 0,
              "DIAGNOSTIC - earliest frame eligible for 7201/EE86 attachment capture");
  REX_SETTING(bool, thp8_efa6_attachment_readback, false,
              "DIAGNOSTIC - paired guest attachments around one exact 24A7/EFA6 draw");
  REX_SETTING(u32, thp8_efa6_attachment_min_frame, 0,
              "DIAGNOSTIC - earliest frame eligible for 24A7/EFA6 attachment capture");
  REX_SETTING(bool, thp8_efa6_attachment_require_native_marker, true,
              "DIAGNOSTIC - require a native presenter marker for EFA6 attachment capture");
  REX_SETTING(bool, thp8_7373_attachment_readback, false,
              "DIAGNOSTIC - paired guest attachments around one exact A6C6/7373 draw");
  REX_SETTING(u32, thp8_7373_attachment_min_frame, 0,
              "DIAGNOSTIC - earliest frame eligible for A6C6/7373 attachment capture");
  REX_SETTING(u32, thp8_7373_attachment_256x128_ordinal, 0,
              "DIAGNOSTIC - one-based ordinal of exact A6C6/7373 256x128 fetch0 draws per frame");
  REX_SETTING(bool, thp8_7373_attachment_require_native_marker, true,
              "DIAGNOSTIC - require a native presenter marker for 7373 attachment capture");
  REX_SETTING(bool, thp8_adee_attachment_readback, false,
              "DIAGNOSTIC - paired guest attachments around one exact 71C2/ADEE draw");
  REX_SETTING(u32, thp8_adee_attachment_min_frame, 0,
              "DIAGNOSTIC - earliest frame eligible for 71C2/ADEE attachment capture");
  REX_SETTING(bool, thp8_adee_attachment_require_native_marker, true,
              "DIAGNOSTIC - require a native presenter marker for ADEE attachment capture");
  REX_SETTING(bool, native_dual_ui_capture, false,
              "DIAGNOSTIC - select the audited two-texture UI pair");
  REX_SETTING(bool, native_attachment_readback, false,
              "DIAGNOSTIC - paired per-sample native draw attachment capture");
  REX_SETTING(std::string, native_texture_readback_path, "",
              "DIAGNOSTIC - private one-shot UI texture output prefix");
  REX_SETTING(std::string, thp8_shadow_readback_folder, "",
              "DIAGNOSTIC - THP8: where the shadow cascade readback writes; set before "
              "gpu_thp8_shadow_readback_request changes");
  REX_SETTING(u32, thp8_shadow_readback_request, 0,
              "DIAGNOSTIC - THP8: a change reads back the shadow cascades (fetch 14/15) at the "
              "next draw sampling both into gpu_thp8_shadow_readback_folder; the game bumps it "
              "per report pack (needs gpu_native_texture_readback)");
  REX_SETTING(bool, native_texture_readback, false,
              "DIAGNOSTIC - enable transfer-source usage for native packet capture");
  REX_SETTING(bool, native_arm_texture_readback, false,
              "DIAGNOSTIC - capture THP8 arm material images bound at guest draws");
  REX_SETTING(u32, native_arm_texture_min_frame, 0,
              "DIAGNOSTIC - earliest guest frame eligible for arm image capture");
  REX_SETTING(bool, thp8_shadow_map_texture_probe, false,
              "DIAGNOSTIC - read back THP8 fetch14 at the first eligible 7373 skater draw");
  REX_SETTING(bool, thp8_shadow_raw_depth_probe, false,
              "DIAGNOSTIC - bounded per-frame 1024-square THP8 depth target copies at resolve");
  REX_SETTING(u32, thp8_shadow_raw_depth_min_frame, 0,
              "DIAGNOSTIC - earliest frame eligible for the raw shadow depth copy");
  REX_SETTING(u32, thp8_shadow_map_texture_min_frame, 0,
              "DIAGNOSTIC - earliest frame eligible for the THP8 fetch14 readback");
  REX_SETTING(bool, thp8_6f1d_texture_probe, false,
              "DIAGNOSTIC - read back the exact THP8 6F1D BC5 texture base and mip 5");
  REX_SETTING(u32, thp8_6f1d_texture_min_frame, 0,
              "DIAGNOSTIC - earliest frame eligible for the THP8 6F1D texture probe");
  REX_SETTING(bool, texture_request_reuse, false,
              "Reuse an exactly unchanged texture request within one submission");
  REX_SETTING(bool, texture_hot_line_cost, false,
              "DIAGNOSTIC - touch two otherwise-cold texture layout cache lines");
  REX_SETTING(bool, texture_last_view_cache, false,
              "Reuse a texture's most recent exactly matching Vulkan image view request");
  REX_SETTING(bool, texture_last_view_cache_stats, false,
              "Log texture last-view-cache engagement counters");
  REX_SETTING(bool, presenter_paint_pipeline_cache_fix, false,
              "Remember the swapchain format of a guest-output paint pipeline");
  REX_SETTING(bool, presenter_paint_pipeline_stats, false,
              "Count UI paints and guest-output paint pipeline churn");
  // THP8 (a4fe91a1): the draw census console commands (flat gpu_census_capture and
  // gpu_census_status through the alias table).
  REX_COMMAND(census_capture, "Capture the configured complete guest GPU frame sequence",
              [](std::string_view) -> Result<void> {
                draw_census::RequestCapture();
                return Ok();
              });
  REX_COMMAND(census_status, "Log draw census request and completion counters",
              [](std::string_view) -> Result<void> {
                draw_census::LogStatus();
                return Ok();
              });
};

}  // namespace rex::gpu::vulkan
