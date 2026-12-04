/**
 * @file        gpu/xenos/draw_census.h
 * @brief       Bounded frame sequence draw census (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <cstddef>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include <rex/types.h>

/**
 * THP8 (a4fe91a1): a capture of every draw, copy and shader of one or more whole guest frames,
 * requested with the gpu.vulkan.census_capture console command. It holds hashes and layout facts
 * only: no guest bytes, microcode, SPIR-V, textures or render target data. The file layout is the
 * fork's THP8DCEN schema 1, unchanged.
 */
namespace rex::gpu::draw_census {

constexpr u32 kSchemaVersion = 1;
constexpr u16 kRecordHeader = 1;
constexpr u16 kRecordShader = 2;
constexpr u16 kRecordDraw = 3;
constexpr u16 kRecordCopy = 4;
constexpr u16 kRecordTrailer = 5;

constexpr u32 kModeNativeFrame = UINT32_C(1) << 0;
constexpr u32 kModeNativeIndex = UINT32_C(1) << 1;
constexpr u32 kModeNativeVertex = UINT32_C(1) << 2;
constexpr u32 kModeCpFastpath = UINT32_C(1) << 3;
constexpr u32 kModeSamplerSetReuse = UINT32_C(1) << 4;
constexpr u32 kModeTextureRequestReuse = UINT32_C(1) << 5;
constexpr u32 kModeTraceGpuStream = UINT32_C(1) << 6;

constexpr u32 kDrawIndexed = UINT32_C(1) << 0;
constexpr u32 kDrawMemexportVertex = UINT32_C(1) << 1;
constexpr u32 kDrawMemexportPixel = UINT32_C(1) << 2;
constexpr u32 kDrawRasterizationDone = UINT32_C(1) << 3;
constexpr u32 kDrawPixelShaderNeeded = UINT32_C(1) << 4;
constexpr u32 kDrawPrimitiveReset = UINT32_C(1) << 5;
constexpr u32 kDrawIndexNative = UINT32_C(1) << 6;
constexpr u32 kDrawVertexBindingOverflow = UINT32_C(1) << 7;
constexpr u32 kDrawTextureOverflow = UINT32_C(1) << 8;
constexpr u32 kDrawSamplerOverflow = UINT32_C(1) << 9;
constexpr u32 kDrawVizQueryKilled = UINT32_C(1) << 10;
// The native index upload path copies without fingerprinting. Keep the frozen
// field zero and make that absence explicit rather than treating zero as a
// stable generation.
constexpr u32 kDrawIndexHashUnavailable = UINT32_C(1) << 11;
// ExecutePacketType3_DRAW_INDX supplies the visibility-query condition above
// the backend IssueDraw interface, so H2 cannot recover whether it killed this
// invocation. Bit 10 stays zero and this bit documents the missing fact.
constexpr u32 kDrawVizQueryStateUnavailable = UINT32_C(1) << 12;

#pragma pack(push, 1)

struct RecordPrefix {
  u16 type;
  u16 size_bytes;
  u32 ordinal;
};

struct HeaderRecord {
  RecordPrefix prefix;
  char magic[8];
  u32 schema_version;
  u32 header_size;
  char sdk_version[64];
  char census_tag[64];
  u32 title_id;
  u32 pid;
  u64 unix_time_ns;
  u64 guest_swap_ordinal;
  u64 vk_frame_current;
  u64 vk_submission;
  u32 mode_flags;
  u32 capacity_draws;
  u16 draw_record_size;
  u16 shader_record_size;
  u16 copy_record_size;
  u16 trailer_size;
  // reserved[0..1] is the opening CommandProcessor::counter() value as a
  // little-endian u64. It counts vblanks as well as swap packets and is
  // informational only; guest_swap_ordinal is the IssueSwap-only ordinal.
  u32 reserved[8];
};

struct ShaderRecord {
  RecordPrefix prefix;
  u64 ucode_hash;
  u8 shader_type;
  u8 memexport;
  u16 vertex_binding_count;
  u32 ucode_dword_count;
  u32 float_count;
  u64 float_bitmap[4];
  u32 bool_bitmap[8];
  u32 loop_bitmap;
  u32 vertex_fetch_bitmap[3];
  u32 texture_mask;
  u64 vertex_layout_hash;
};

struct VertexBindingRecord {
  u8 fetch_constant;
  u8 endian;
  u8 residency_result;
  u8 hash_valid;
  u32 address_bytes;
  u32 size_bytes;
  u32 stride_words;
  u64 content_hash;
};

struct TextureRecord {
  u8 fetch_constant;
  u8 swizzled_signs;
  u16 pad;
  u32 host_swizzle;
  u8 key[16];
};

struct SamplerRecord {
  u8 fetch_constant;
  u8 stage;
  u16 pad;
  u32 parameters;
};

struct DrawRecord {
  RecordPrefix prefix;
  u32 draw_ordinal;
  u64 vk_submission;
  u32 flags;
  u8 guest_prim_type;
  u8 host_prim_type;
  u8 host_vs_type;
  u8 index_buffer_type;
  u8 index_format;
  u8 index_endian;
  u8 edram_mode;
  u8 msaa_samples;
  u32 guest_vertex_count;
  u32 host_vertex_count;
  u32 guest_index_base;
  u32 guest_index_bytes;
  u64 index_content_hash;
  u64 vs_hash;
  u64 vs_mod;
  u64 ps_hash;
  u64 ps_mod;
  u64 pipeline_desc_hash;
  u32 render_pass_key;
  u32 rb_surface_info;
  u32 rb_modecontrol;
  u32 rb_colorcontrol;
  u32 rb_depthcontrol_normalized;
  u32 rb_color_mask_normalized;
  u32 rb_color_info[4];
  u32 rb_depth_info;
  u32 rb_blendcontrol[4];
  u32 rb_stencilrefmask;
  u32 rb_stencilrefmask_bf;
  u32 rb_alpha_ref_bits;
  u32 pa_su_sc_mode_cntl;
  u32 pa_cl_vte_cntl;
  u32 pa_sc_window_scissor_tl;
  u32 pa_sc_window_scissor_br;
  u32 sq_program_cntl;
  u32 sq_context_misc;
  f32 vp_xy_offset[2];
  f32 vp_xy_extent[2];
  f32 vp_z_min;
  f32 vp_z_max;
  u32 sc_offset[2];
  u32 sc_extent[2];
  u64 float_dirty[8];
  u32 fetch_dirty[6];
  u32 boolloop_dirty_writes;
  u64 vs_const_block_hash;
  u64 ps_const_block_hash;
  u32 vs_reg_hash[256];
  u32 ps_reg_hash[256];
  u32 used_texture_mask;
  u8 vertex_binding_count;
  u8 texture_count;
  u8 sampler_count_vs;
  u8 sampler_count_ps;
  VertexBindingRecord vertex_bindings[16];
  TextureRecord textures[16];
  SamplerRecord samplers[16];
};

struct CopyRecord {
  RecordPrefix prefix;
  u32 draws_before;
  u32 rb_copy_control;
  u32 rb_copy_dest_info;
  u32 rb_copy_dest_base;
  u32 rb_copy_dest_pitch;
  u32 written_address;
  u32 written_length;
  u32 rb_surface_info;
  u32 rb_color_info0;
  u32 rb_depth_info;
  u32 rb_modecontrol;
  u8 readback_path;
  u8 pad[3];
};

struct TrailerRecord {
  RecordPrefix prefix;
  u32 draws_recorded;
  u32 draws_skipped;
  u32 copies;
  u32 shaders;
  u32 requested;
  u32 started;
  u32 completed;
  u32 dropped;
  u32 truncated;
  u32 overflow_vertex;
  u32 overflow_texture;
  u32 overflow_sampler;
  i64 draw_calls_snapshot;
  u64 bytes_written;
  u64 guest_swap_ordinal_close;
};

#pragma pack(pop)

static_assert(sizeof(RecordPrefix) == 8);
static_assert(sizeof(HeaderRecord) == 240);
static_assert(sizeof(ShaderRecord) == 120);
static_assert(sizeof(VertexBindingRecord) == 24);
static_assert(sizeof(TextureRecord) == 24);
static_assert(sizeof(SamplerRecord) == 8);
static_assert(sizeof(DrawRecord) == 3292);
static_assert(sizeof(CopyRecord) == 56);
static_assert(sizeof(TrailerRecord) == 80);

/** Requests a capture of the configured frame sequence at the next swap. Any thread. */
void RequestCapture();

/** Logs the request and completion counters. Any thread. */
void LogStatus();

/**
 * The only normal path boundary hook: one relaxed load at the swap, false until a capture is
 * requested.
 */
bool HasPendingRequest();

/** Capture settings, read when a capture frame opens. */
struct CaptureConfig {
  /** Output directory; empty falls back to the directory of the perf CSV log. */
  std::filesystem::path directory;
  std::string tag;
  i32 capacity_draws = 4096;
  /** Consecutive frames per request, clamped to 1-8. */
  i32 sequence_frames = 1;
};

/** Records one capture at a time on the command processor thread. */
class Recorder {
 public:
  bool IsRecording() const { return recording_ && !capture_truncated_; }
  bool HasOpenCapture() const { return recording_; }

  /**
   * Closes an open capture frame and opens the next one of a sequence or a requested one.
   *
   * @return True when this boundary opened a capture frame; the caller then resets its per frame
   *         dirty state tracking.
   */
  bool OnSwap(const CaptureConfig& config, u32 title_id, u64 guest_swap_ordinal,
              u64 guest_vblank_counter, u64 vk_frame_current, u64 vk_submission, u32 mode_flags,
              i64 draw_calls_snapshot);

  bool RecordShader(ShaderRecord record);
  bool RecordDraw(DrawRecord record);
  bool RecordCopy(CopyRecord record);
  void NoteDrawSkipped();

 private:
  bool Start(const CaptureConfig& config, u32 title_id, u64 guest_swap_ordinal,
             u64 guest_vblank_counter, u64 vk_frame_current, u64 vk_submission, u32 mode_flags);
  void Complete(u64 guest_swap_ordinal_close, i64 draw_calls_snapshot, bool release_storage);
  bool Append(const void* data, size_t size, bool reserve_trailer = true);
  void MarkTruncated();

  bool recording_ = false;
  bool capture_truncated_ = false;
  u32 capacity_draws_ = 0;
  u32 event_ordinal_ = 0;
  u32 draws_recorded_ = 0;
  u32 draws_skipped_ = 0;
  u32 copies_ = 0;
  u32 shaders_ = 0;
  u32 overflow_vertex_ = 0;
  u32 overflow_texture_ = 0;
  u32 overflow_sampler_ = 0;
  u32 sequence_frames_remaining_ = 0;
  u64 guest_swap_ordinal_open_ = 0;
  size_t max_buffer_bytes_ = 0;
  std::filesystem::path output_path_;
  std::vector<u8> buffer_;
  std::vector<std::pair<u64, u8>> shaders_seen_;
};

}  // namespace rex::gpu::draw_census
