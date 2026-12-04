/**
 * @file        rex/gpu/native_guest_output.h
 * @brief       Native guest output probe ABI shared with the title renderer (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <cstdint>

#define REX_NATIVE_GUEST_VERTEX_STATE_VERSION 3
#define REX_NATIVE_GUEST_VERTEX_PROBE_DIAGNOSTIC_VERSION 1
#define REX_NATIVE_GUEST_SHADER_CONSTANTS_VERSION 1
#define REX_NATIVE_GUEST_VERTEX_PAYLOAD_VERSION 2
#define REX_NATIVE_GUEST_CURRENT_CLEAR_VERSION 2
#define REX_NATIVE_GUEST_RETAINED_CLEAR_PAYLOAD_VERSION 1
#define REX_NATIVE_GUEST_GAMMA_RAMP_VERSION 1
#define REX_NATIVE_GUEST_ORDERED_DRAW_TOKEN_VERSION 1
#define REX_NATIVE_GUEST_TRANSFER_STATE_VERSION 2
#define REX_NATIVE_GUEST_INDEX_STATE_VERSION 1
#define REX_NATIVE_GUEST_SHADER_CONTROL_VERSION 1

namespace rex::gpu {

enum class NativeGuestOutputBackend : uint32_t {
  kUnknown = 0,
  kD3D12 = 1,
  kVulkan = 2,
};

struct NativeGuestDrawGeometry {
  uint32_t index_guest_base = 0;
  uint32_t index_size_bytes = 0;
  uint32_t vertex_binding_count = 0;
  uint32_t vertex_fetch_constants[4]{};
  uint32_t vertex_guest_bases[4]{};
  uint32_t vertex_size_bytes[4]{};
};

// Raw parser/execution registers for an indexed draw, before host primitive
// conversion. These are metadata evidence, not a normalized native index buffer.
struct NativeGuestIndexState {
  bool valid = false;
  uint32_t dma_base = 0, dma_size = 0, draw_initiator = 0, reset_index = 0;
};

struct NativeGuestDrawTextures {
  uint32_t used_fetch_mask = 0;
  uint32_t fetch_dwords[32][6]{};
};

// Read-only Vulkan draw-state evidence. All arrays are owned scalar copies;
// this is not a guest memory epoch, shader execution or presentation witness.
struct NativeGuestVertexState {
  uint32_t sq_vs_const = 0;
  uint32_t constant_count = 0;
  uint32_t constant_used_mask = 0;
  uint32_t constant_indices[8]{};
  uint32_t constant_bits[8][4]{};
  uint32_t pa_cl_vte_cntl = 0, pa_cl_clip_cntl = 0;
  uint32_t pa_su_vtx_cntl = 0, pa_su_sc_mode_cntl = 0;
  uint32_t pa_sc_window_offset = 0;
  // X scale/offset, Y scale/offset, Z scale/offset, in guest register order.
  uint32_t guest_viewport_bits[6]{};
  bool half_pixel_offset = false;
  uint32_t resolution_scale[2]{};
  uint32_t host_viewport_offset[2]{}, host_viewport_extent[2]{};
  float host_z_min = 0, host_z_max = 0;
  float ndc_scale[3]{}, ndc_offset[3]{};
  uint32_t scissor_offset[2]{}, scissor_extent[2]{};
  // Actual cached dynamic Vulkan state (includes empty-viewport fallback and
  // resolution scaling). Above scissor is unscaled guest GetScissor output.
  float dynamic_viewport[6]{};  // x,y,width,height,minDepth,maxDepth
  int32_t dynamic_scissor_offset[2]{};
  uint32_t dynamic_scissor_extent[2]{};
  uint32_t host_primitive_type = 0, host_vertex_shader_type = 0;
  uint32_t processed_index_buffer_type = 0;
  uint32_t vgt_indx_offset = 0, vgt_min_vtx_indx = 0, vgt_max_vtx_indx = 0;
  uint32_t vertex_fetch_count = 0, captured_vertex_fetch_count = 0;
  uint32_t vertex_fetch_indices[4]{}, vertex_fetch_words[4][2]{};
  uint32_t render_target_path = 0, rb_surface_info = 0;
  uint32_t rb_color_info[4]{}, rb_depth_info = 0;
  uint32_t rb_colorcontrol = 0, rb_alpha_ref_bits = 0;
  uint32_t rb_depthcontrol = 0, rb_color_mask = 0;
  uint32_t rb_modecontrol = 0, rb_blendcontrol[4]{}, rb_stencilrefmask = 0;
  // True only after parser admission has resolved any PM4 bin predicate and
  // no unresolved GPU condition / query effect remains at this backend draw.
  // Inert query IDs are allowed; query enable, kill and unknown bits are not.
  bool unconditional = false;
};

struct NativeGuestShaderConstants {
  uint32_t constant_count = 0;
  uint32_t constant_used_mask = 0;
  uint32_t constant_indices[8]{};
  uint32_t constant_bits[8][4]{};
};

enum class NativeGuestClearPayloadSource : uint32_t {
  kUnavailable = 0,
  kFreshStaging,
  kRetainedStaging,
};

enum class NativeGuestRetainedClearPayloadResult : uint32_t {
  kNotRead = 0,
  kDisabled,
  kUnsupportedDraw,
  kNotRegistered,
  kNoPublication,
  kPageSequenceChanged,
  kIdentityMismatch,
  kCompleteFresh,
  kCompleteRetained,
};

// Distinct draw and upload namespaces. The original upload identity is never
// restamped from residency hashes or relabelled as a new draw's staging copy.
struct NativeGuestRetainedClearPayload {
  NativeGuestClearPayloadSource source = NativeGuestClearPayloadSource::kUnavailable;
  uint64_t current_draw_serial = 0, original_upload_serial = 0;
  // Zero means the real upload happened outside an audited clear draw.
  uint64_t original_upload_draw_serial = 0, buffer_generation = 0;
  uint64_t registration_serial = 0, page_write_sequence = 0;
  uint32_t guest_base = 0, descriptor_0 = 0, descriptor_1 = 0;
  uint8_t bytes[84]{};
  bool operator==(const NativeGuestRetainedClearPayload&) const = default;
};

inline bool NativeGuestRetainedClearPayloadMatches(
    const NativeGuestRetainedClearPayload& current,
    const NativeGuestRetainedClearPayload& requested) {
  return (current.source == NativeGuestClearPayloadSource::kFreshStaging ||
          current.source == NativeGuestClearPayloadSource::kRetainedStaging) &&
         current.current_draw_serial && current.original_upload_serial &&
         current.buffer_generation && current.registration_serial && current.page_write_sequence &&
         current == requested;
}

// Owned scalar request for one audited clear of CURRENT SDK-owned targets.
// Usable only in the synchronous current-draw callback; never a frame clear.
struct NativeGuestClearRequest {
  uint64_t draw_serial = 0;
  uint32_t width = 0, height = 0;
  uint32_t color_base_tiles = 0, depth_base_tiles = 0, msaa_samples = 0;
  float color[4]{};
  float depth = 0;
  uint32_t stencil = 0;
  // Unavailable selects the unchanged single-draw staging contract. Otherwise
  // issue must compare this complete echo against a newly checked publication.
  NativeGuestRetainedClearPayload retained_payload{};
};

enum class NativeGuestClearResult : uint32_t {
  kNotAttempted = 0,
  kIssued,
  kInvalidRequest,
  kBindingMismatch,
  kUnsupportedTargets,
  kUnsupportedMsaa,
  kAliasedOrWrappedEdram,
  kInvalidRectangle,
  kAlreadyIssued,
  kUnsupportedDraw,
};

enum class NativeGuestVertexPayloadResult : uint32_t {
  kNotRead = 0,
  kComplete,
  kNotArmed,
  kUnsupportedRoute,
  kGeometryMismatch,
  kFetchChanged,
  kNoFreshStaging,
};

// Vulkan UpdateBindings accepts these two raw values and uploads from the
// fixed VS bank; do not substitute the interpreter's base/size mapping.
inline bool NativeGuestVertexConstantRequestValid(uint32_t sq_vs_const, const uint32_t* indices,
                                                  uint32_t count) {
  if ((sq_vs_const != 0 && sq_vs_const != 0x000ff000) || count > 8 || (count && !indices))
    return false;
  for (uint32_t i = 0; i < count; ++i)
    if (indices[i] >= 256)
      return false;
  return true;
}

// For a valid zero-constant state request at a Vulkan draw, report the first
// of the two state guards that would reject it. This does not relax either
// guard or turn a rejected draw into an attachment/scene-input witness.
inline uint32_t NativeGuestVertexZeroRequestFailure(uint32_t sq_vs_const,
                                                    const NativeGuestDrawGeometry& geometry) {
  if (sq_vs_const != 0 && sq_vs_const != 0x000ff000)
    return 1;
  for (uint32_t i = 0; i < geometry.vertex_binding_count && i < 4; ++i) {
    if (geometry.vertex_fetch_constants[i] >= 96)
      return 2;
  }
  return 0;
}

struct NativeGuestVertexProbeDiagnostic {
  uint32_t raw_sq_vs_const = UINT32_MAX;
  // 0: valid zero-constant request; 1: SQ_VS_CONST; 2: vertex fetch index.
  uint32_t zero_request_failure = 0;
};

struct NativeGuestMemoryRange {
  uint32_t guest_base = 0;
  uint32_t size_bytes = 0;
};

// Bounded CPU staging bytes for up to the first four vertices of an audited draw.
// Not GPU readback, a guest producer epoch, or a presentation witness.
struct NativeGuestVertexPayload {
  uint32_t guest_base = 0, size_bytes = 0, stride_bytes = 0;
  uint32_t fetch_constant = 0, endian = 0, vertex_count = 0;
  uint64_t draw_serial = 0, write_seq = 0;
  uint8_t bytes[144]{};
};

struct NativeGuestRangeOverlapCensus {
  uint32_t title_ranges = 0;
  uint32_t previous_ranges = 0;
  uint32_t new_title_ranges = 0;
  uint32_t closure_components = 0;
  uint32_t closure_previous_ranges = 0;
  uint64_t closure_union_bytes = 0;
  uint64_t previous_union_bytes = 0;
};

struct NativeGuestDisjointUploadCensus {
  uint32_t requested_ranges = 0;
  uint32_t union_ranges = 0;
  uint32_t failed_ranges = 0;
  bool limit_exceeded = false;
  uint64_t requested_bytes = 0;
  uint64_t union_bytes = 0;
  uint64_t uploaded_bytes = 0;
};

struct NativeGuestDisjointDrawCensus {
  uint32_t requested_ranges = 0;
  uint32_t covered_ranges = 0;
  uint32_t stale_ranges = 0;
  uint64_t compared_bytes = 0;
  bool fully_covered = false;
  bool exact = false;
};

// Integer execution state: eight packed boolean words and 32 shared loop words.
struct NativeGuestShaderControl {
  uint32_t words[40]{};
};

struct NativeGuestOutputProbeContext {
  NativeGuestOutputBackend backend = NativeGuestOutputBackend::kUnknown;
  uint64_t current_frame = 0;
  uint32_t guest_output_width = 0;
  uint32_t guest_output_height = 0;
  uint32_t display_width = 0;
  uint32_t display_height = 0;
  // Owned packed DC_LUT_30_COLOR entries for the current command-processor
  // state. Each word stores B10:G10:R10 in bits 0:29.
  bool gamma_ramp_256_valid = false;
  uint32_t gamma_ramp_256[256]{};

  // Set after a guest EDRAM copy / resolve command has completed
  // successfully. Such commands bypass the normal draw callback entirely.
  bool current_transfer_valid = false;
  // Scalar oracle from the execution register file for this IssueCopy. The
  // written range is returned by Resolve. Success is command acceptance, not
  // a GPU completion fence, CPU producer ownership, or native bypass authority.
  uint32_t current_transfer_register_count = 0;
  uint32_t current_transfer_register_indices[17]{};
  uint32_t current_transfer_register_words[17]{};
  uint32_t current_transfer_written_address = 0;
  uint32_t current_transfer_written_length = 0;

  // Frame-scoped, backend-owned command surface. The callback may use this
  // only while it is running. Returning true after a successful clear tells
  // the command processor that the title supplied the complete guest output
  // for this frame and that the normal emulated output path must be skipped.
  void* command_context = nullptr;
  bool (*clear_guest_output)(void* command_context, const float rgba[4]) = nullptr;
  bool (*draw_test_triangle)(void* command_context) = nullptr;
  bool (*resolve_shader)(void* command_context, bool vertex, uint32_t guest_address,
                         uint32_t dword_count, uint64_t* ucode_hash) = nullptr;
  uint32_t draw_shader_count = 0;
  bool (*resolve_draw_shaders)(void* command_context, uint32_t draw_index,
                               uint64_t* vertex_ucode_hash, uint64_t* pixel_ucode_hash,
                               uint32_t* primitive_type, uint32_t* index_count,
                               bool* indexed) = nullptr;
  bool (*resolve_draw_geometry)(void* command_context, uint32_t draw_index,
                                NativeGuestDrawGeometry* geometry) = nullptr;

  // Set only while the callback is running at a real backend draw. The
  // diagnostic command duplicates that already-bound draw immediately in the
  // same render pass. Returning true has no meaning at this phase; normal
  // output handling still happens at the frame boundary.
  // `current_draw_prepare` is offered once before any submission, primitive,
  // residency, texture or descriptor work for the draw. It carries no backend
  // draw identity and is observation-only; the return value is ignored.
  bool current_draw_prepare = false;
  bool (*census_current_range_overlap)(void* command_context, const NativeGuestMemoryRange* ranges,
                                       uint32_t range_count,
                                       NativeGuestRangeOverlapCensus* result) = nullptr;
  bool (*upload_current_ranges_disjoint)(void* command_context,
                                         const NativeGuestMemoryRange* ranges, uint32_t range_count,
                                         NativeGuestDisjointUploadCensus* result) = nullptr;
  bool (*upload_current_ranges_disjoint_incremental)(
      void* command_context, const NativeGuestMemoryRange* ranges, uint32_t range_count, bool reset,
      NativeGuestDisjointUploadCensus* result) = nullptr;
  bool current_draw_valid = false;
  // Exact ordered-marker identity of this parsed/issued draw. UINT32_MAX
  // means absent or mismatched. Diagnostic token only, never bypass authority.
  uint32_t current_ordered_draw_token = UINT32_MAX;
  uint64_t current_vertex_ucode_hash = 0;
  uint64_t current_pixel_ucode_hash = 0;
  // Backend-owned immutable host-endian words, valid only during this probe.
  const uint32_t* current_vertex_ucode = nullptr;
  uint32_t current_vertex_ucode_dword_count = 0;
  const uint32_t* current_pixel_ucode = nullptr;
  uint32_t current_pixel_ucode_dword_count = 0;
  uint32_t current_primitive_type = 0;
  uint32_t current_index_count = 0;
  bool current_indexed = false;
  uint32_t current_index_element_size = 0;
  NativeGuestIndexState current_index_state{};
  bool current_primitive_reset_scan_valid = false;
  bool current_primitive_reset_used = false;
  bool current_ffff_vertex_index_used = false;
  NativeGuestDrawGeometry current_geometry{};
  NativeGuestDrawTextures current_textures{};
  bool (*census_current_geometry_disjoint)(void* command_context,
                                           uint32_t expected_index_guest_base,
                                           uint32_t expected_index_size_bytes,
                                           const NativeGuestDrawGeometry* expected_geometry,
                                           NativeGuestDisjointDrawCensus* result) = nullptr;
  bool (*duplicate_current_draw)(void* command_context) = nullptr;
  bool (*issue_current_indexed_draw)(void* command_context, uint32_t expected_index_guest_base,
                                     uint32_t expected_index_size_bytes,
                                     uint32_t expected_index_element_size,
                                     const NativeGuestDrawGeometry* expected_geometry,
                                     const NativeGuestDrawTextures* expected_textures) = nullptr;
  // Available only at current_draw_valid, callable only during this callback.
  // False clears result; zero constants requests raster state only. No guest
  // memory reads, draw changes, allocations or interpreter execution.
  bool (*read_current_vertex_state)(void* command_context, const uint32_t* constant_indices,
                                    uint32_t constant_count,
                                    NativeGuestVertexState* result) = nullptr;
  // Reads the fixed 256-vector pixel bank selected for this draw. The result
  // contains owned scalar copies and is valid after the callback returns.
  bool (*read_current_pixel_constants)(void* command_context, const uint32_t* constant_indices,
                                       uint32_t constant_count,
                                       NativeGuestShaderConstants* result) = nullptr;
  // Default-off staging observer; zero serial means this draw was not armed.
  // Same-draw successful uploads only; cache hits may be unavailable. False
  // clears result. No additional guest reads, uploads or GPU readback.
  uint64_t current_vertex_payload_capture_serial = 0;
  bool (*read_current_vertex_payload)(void* command_context,
                                      NativeGuestVertexPayload* result) = nullptr;
  NativeGuestVertexPayloadResult (*current_vertex_payload_result)(void* command_context) = nullptr;
  bool (*read_current_retained_clear_payload)(void* command_context,
                                              NativeGuestRetainedClearPayload* result) = nullptr;
  NativeGuestRetainedClearPayloadResult (*current_retained_clear_payload_result)(
      void* command_context) = nullptr;
  // Exactly one issue is permitted for this draw serial. Failed recognition
  // or backend admission preserves the original draw, even if the probe
  // returns true. An issued clear suppresses the original even if the probe
  // mistakenly returns false, preventing a double operation.
  bool (*clear_current_render_targets)(void* command_context,
                                       const NativeGuestClearRequest* request) = nullptr;
  NativeGuestClearResult (*current_clear_result)(void* command_context) = nullptr;
  // Draw-scoped scalar oracle only. No guest reads, allocations, GPU work or
  // mutation. Appended to preserve the offsets of existing probe fields.
  bool (*read_current_shader_control)(void* command_context,
                                      NativeGuestShaderControl* result) = nullptr;
  // Draw-scoped scalar evidence for a failed read_current_vertex_state call.
  // Appended to preserve all existing probe offsets. No guest or GPU reads.
  NativeGuestVertexProbeDiagnostic current_vertex_probe_diagnostic{};
};

using NativeGuestOutputProbe = bool (*)(const NativeGuestOutputProbeContext& context,
                                        void* user_data);

}  // namespace rex::gpu
