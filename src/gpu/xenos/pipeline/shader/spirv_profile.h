/**
 * @file        gpu/xenos/pipeline/shader/spirv_profile.h
 * @brief       SPIR-V translation profile capture and canonical JSON (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

// Explicit owner-local translation profile, not a shader pack or import API.
// SDK/compiler source receipts MUST be bound externally by packaging. Embedding
// a receipt of this compiled source into itself would be self-referential.
#include <array>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "gpu/xenos/pipeline/shader/spirv_translator.h"

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace rex::gpu {

#define REX_SPIRV_PROFILE_FEATURES(X)           \
  X(u32, spirv_version)                         \
  X(u32, max_storage_buffer_range)              \
  X(bool, full_draw_index_uint32)               \
  X(bool, vertex_pipeline_stores_and_atomics)   \
  X(bool, fragment_stores_and_atomics)          \
  X(bool, clip_distance)                        \
  X(bool, cull_distance)                        \
  X(bool, image_view_format_swizzle)            \
  X(bool, signed_zero_inf_nan_preserve_float32) \
  X(bool, denorm_flush_to_zero_float32)         \
  X(bool, rounding_mode_rte_float32)            \
  X(bool, fragment_shader_sample_interlock)     \
  X(bool, demote_to_helper_invocation)          \
  X(bool, sample_rate_shading)

struct SpirvTranslationProfile {
  struct Features {
#define REX_PROFILE_DECLARE(type, name) type name = {};
    REX_SPIRV_PROFILE_FEATURES(REX_PROFILE_DECLARE)
#undef REX_PROFILE_DECLARE
  } features;
  struct Renderer {
    bool native_2x_msaa_with_attachments = false;
    bool native_2x_msaa_no_attachments = false;
    bool edram_fragment_shader_interlock = false;
    u32 draw_resolution_scale_x = 1, draw_resolution_scale_y = 1;
    bool constants_dynamic_offsets = false;
    bool constants_descriptor_write_merge = false;
    u32 guest_shader_vertex_stages = VK_SHADER_STAGE_VERTEX_BIT;
  } renderer;
  struct DeviceQualification {
    u32 api_version = VK_API_VERSION_1_0;
    bool khr_spirv_1_4_enabled_or_promoted = false;
    bool scalar_block_layout_enabled = false;
    bool geometry_shader_enabled = false, tessellation_shader_enabled = false;
    u32 vendor_id = 0, device_id = 0, driver_version = 0;
  } device;
};

inline SpirvTranslationProfile CaptureSpirvTranslationProfile(
    const SPIRVShaderTranslator::Features& features, SpirvTranslationProfile::Renderer renderer,
    SpirvTranslationProfile::DeviceQualification device) {
  SpirvTranslationProfile profile;
#define REX_PROFILE_COPY(type, name) profile.features.name = features.name;
  REX_SPIRV_PROFILE_FEATURES(REX_PROFILE_COPY)
#undef REX_PROFILE_COPY
  // Mirror the translator constructor's resolution-scale normalization.
  if (!renderer.draw_resolution_scale_x)
    renderer.draw_resolution_scale_x = 1;
  if (!renderer.draw_resolution_scale_y)
    renderer.draw_resolution_scale_y = 1;
  profile.renderer = renderer;
  profile.device = device;
  return profile;
}

struct SpirvProfileSystemField {
  const char* name;
  size_t offset, size;
  const char* scalar_type;
  size_t host_array_rank, extent_0, extent_1, stride_0, stride_1;
  int guest_spirv_member;  // -1: alias or helper-only member, not guest block.
  const char* spirv_type;
  size_t spirv_array_stride;
};

template <typename T>
constexpr SpirvProfileSystemField MakeSpirvProfileSystemField(const char* name, size_t offset,
                                                              const char* scalar_type, int member,
                                                              const char* spirv_type,
                                                              size_t array_stride) {
  static_assert(std::rank_v<T> <= 2);
  return {name,
          offset,
          sizeof(T),
          scalar_type,
          std::rank_v<T>,
          std::extent_v<T, 0>,
          std::extent_v<T, 1>,
          std::rank_v<T> ? sizeof(std::remove_extent_t<T>) : 0,
          std::rank_v<T> == 2 ? sizeof(std::remove_all_extents_t<T>) : 0,
          member,
          spirv_type,
          array_stride};
}

// Explicit guest member order/types mirror BeginTranslation, not host ordering.
// In particular u32[8] is uvec4[2], and keep_mask[4][2] is uvec4[2].
#define REX_PROFILE_FIELD(name, scalar, member, spirv, stride)                              \
  MakeSpirvProfileSystemField<decltype(SPIRVShaderTranslator::SystemConstants::name)>(      \
      #name, offsetof(SPIRVShaderTranslator::SystemConstants, name), scalar, member, spirv, \
      stride)
inline constexpr SpirvProfileSystemField kSpirvProfileSystemFields[] = {
    REX_PROFILE_FIELD(flags, "u32", 0, "u32", 0),
    REX_PROFILE_FIELD(vertex_index_load_address, "u32", 1, "u32", 0),
    REX_PROFILE_FIELD(vertex_index_endian, "u32:xenos.Endian", 2, "u32", 0),
    REX_PROFILE_FIELD(line_loop_closing_index, "u32", 3, "u32", 0),
    REX_PROFILE_FIELD(vertex_base_index, "i32", 4, "i32", 0),
    REX_PROFILE_FIELD(vertex_index_reset, "u32", 5, "u32", 0),
    REX_PROFILE_FIELD(compute_memexport_vertex_count, "u32", 6, "u32", 0),
    REX_PROFILE_FIELD(user_clip_planes, "f32", 7, "f32x4[6]", 16),
    REX_PROFILE_FIELD(vertex_index_min, "u32", 8, "u32", 0),
    REX_PROFILE_FIELD(vertex_index_max, "u32", 9, "u32", 0),
    REX_PROFILE_FIELD(ndc_scale, "f32", 10, "f32x3", 0),
    REX_PROFILE_FIELD(point_vertex_diameter_min, "f32", 11, "f32", 0),
    REX_PROFILE_FIELD(ndc_offset, "f32", 12, "f32x3", 0),
    REX_PROFILE_FIELD(point_vertex_diameter_max, "f32", 13, "f32", 0),
    REX_PROFILE_FIELD(point_constant_diameter, "f32", 14, "f32x2", 0),
    REX_PROFILE_FIELD(point_screen_diameter_to_ndc_radius, "f32", 15, "f32x2", 0),
    REX_PROFILE_FIELD(textures_resolution_scaled, "u32", 16, "u32", 0),
    REX_PROFILE_FIELD(texture_swizzled_signs, "u32", 17, "u32x4[2]", 16),
    REX_PROFILE_FIELD(texture_swizzles, "u32", 18, "u32x4[4]", 16),
    REX_PROFILE_FIELD(alpha_test_reference, "f32", 19, "f32", 0),
    REX_PROFILE_FIELD(alpha_to_mask, "u32", 20, "u32", 0),
    REX_PROFILE_FIELD(edram_32bpp_tile_pitch_dwords_scaled, "u32", 21, "u32", 0),
    REX_PROFILE_FIELD(edram_depth_base_dwords_scaled, "u32", 22, "u32", 0),
    REX_PROFILE_FIELD(color_exp_bias, "f32", 23, "f32x4", 0),
    REX_PROFILE_FIELD(edram_poly_offset_front_scale, "f32", 24, "f32", 0),
    REX_PROFILE_FIELD(edram_poly_offset_back_scale, "f32", 25, "f32", 0),
    REX_PROFILE_FIELD(edram_poly_offset_front_offset, "f32", 26, "f32", 0),
    REX_PROFILE_FIELD(edram_poly_offset_back_offset, "f32", 27, "f32", 0),
    REX_PROFILE_FIELD(edram_stencil_front, "u32", 28, "u32x2", 0),
    REX_PROFILE_FIELD(edram_stencil_back, "u32", 29, "u32x2", 0),
    REX_PROFILE_FIELD(edram_rt_base_dwords_scaled, "u32", 30, "u32x4", 0),
    REX_PROFILE_FIELD(edram_rt_format_flags, "u32", 31, "u32x4", 0),
    REX_PROFILE_FIELD(edram_rt_blend_factors_ops, "u32", 32, "u32x4", 0),
    REX_PROFILE_FIELD(edram_rt_keep_mask, "u32", 33, "u32x4[2]", 16),
    REX_PROFILE_FIELD(edram_rt_clamp, "f32", 34, "f32x4[4]", 16),
    REX_PROFILE_FIELD(edram_blend_constant, "f32", 35, "f32x4", 0),
    REX_PROFILE_FIELD(tessellation_factor_range_min, "f32", -1, "helper_only:f32", 0),
    REX_PROFILE_FIELD(tessellation_factor_range_max, "f32", -1, "helper_only:f32", 0),
    REX_PROFILE_FIELD(edram_stencil_front_reference_masks, "u32", -1, "alias:front[0]", 0),
    REX_PROFILE_FIELD(edram_stencil_front_func_ops, "u32", -1, "alias:front[1]", 0),
    REX_PROFILE_FIELD(edram_stencil_back_reference_masks, "u32", -1, "alias:back[0]", 0),
    REX_PROFILE_FIELD(edram_stencil_back_func_ops, "u32", -1, "alias:back[1]", 0),
};
#undef REX_PROFILE_FIELD

struct SpirvProfileSystemFlag {
  const char* name;
  u32 shift, width, mask;
};
#define REX_PROFILE_FLAG(name) \
  {#name, SPIRVShaderTranslator::kSysFlag##name##Shift, 1, SPIRVShaderTranslator::kSysFlag##name}
inline constexpr SpirvProfileSystemFlag kSpirvProfileSystemFlags[] = {
    REX_PROFILE_FLAG(VertexIndexLoad),
    REX_PROFILE_FLAG(ComputeOrPrimitiveVertexIndexLoad),
    REX_PROFILE_FLAG(ComputeOrPrimitiveVertexIndexLoad32Bit),
    REX_PROFILE_FLAG(ComputeOrPrimitiveVertexIndexReset),
    REX_PROFILE_FLAG(ComputeMemExportPatchIndexFromInvocation),
    REX_PROFILE_FLAG(ComputeMemExportPatchIndexInRegister1),
    REX_PROFILE_FLAG(ComputeMemExportTriangleCPIndexed),
    REX_PROFILE_FLAG(ComputeMemExportQuadCPIndexed),
    REX_PROFILE_FLAG(XYDividedByW),
    REX_PROFILE_FLAG(ZDividedByW),
    REX_PROFILE_FLAG(WNotReciprocal),
    REX_PROFILE_FLAG(PrimitivePolygonal),
    REX_PROFILE_FLAG(PrimitiveLine),
    {"MsaaSamples", SPIRVShaderTranslator::kSysFlagMSAASamplesShift, xenos::kMSAASamplesBits,
     ((1u << xenos::kMSAASamplesBits) - 1u) << SPIRVShaderTranslator::kSysFlagMSAASamplesShift},
    REX_PROFILE_FLAG(DepthFloat24),
    REX_PROFILE_FLAG(AlphaPassIfLess),
    REX_PROFILE_FLAG(AlphaPassIfEqual),
    REX_PROFILE_FLAG(AlphaPassIfGreater),
    REX_PROFILE_FLAG(ConvertColor0ToGamma),
    REX_PROFILE_FLAG(ConvertColor1ToGamma),
    REX_PROFILE_FLAG(ConvertColor2ToGamma),
    REX_PROFILE_FLAG(ConvertColor3ToGamma),
    REX_PROFILE_FLAG(FSIDepthStencil),
    REX_PROFILE_FLAG(FSIDepthPassIfLess),
    REX_PROFILE_FLAG(FSIDepthPassIfEqual),
    REX_PROFILE_FLAG(FSIDepthPassIfGreater),
    REX_PROFILE_FLAG(FSIDepthWrite),
    REX_PROFILE_FLAG(FSIStencilTest),
    REX_PROFILE_FLAG(FSIDepthStencilEarlyWrite),
};
#undef REX_PROFILE_FLAG
static_assert(std::size(kSpirvProfileSystemFlags) + xenos::kMSAASamplesBits - 1 ==
              SPIRVShaderTranslator::kSysFlagCount);

namespace spirv_profile_detail {
inline constexpr size_t kMaximumJsonBytes = 65536;
class Json {
 public:
  void Raw(std::string_view text) {
    if (text.size() > kMaximumJsonBytes - data_.size()) {
      valid_ = false;
      return;
    }
    data_.append(text);
  }
  void String(std::string_view text) {
    Raw("\"");
    for (unsigned char c : text) {
      if (c == '"' || c == '\\') {
        Raw("\\");
        Raw(std::string_view(reinterpret_cast<const char*>(&c), 1));
      } else if (c < 32) {
        constexpr char hex[] = "0123456789abcdef";
        char escaped[] = {'\\', 'u', '0', '0', hex[c >> 4], hex[c & 15]};
        Raw(std::string_view(escaped, sizeof(escaped)));
      } else
        Raw(std::string_view(reinterpret_cast<const char*>(&c), 1));
    }
    Raw("\"");
  }
  void Key(std::string_view key) {
    String(key);
    Raw(":");
  }
  void Value(std::string_view key, std::string_view value) {
    Key(key);
    String(value);
    Raw(",");
  }
  void Value(std::string_view key, const char* value) { Value(key, std::string_view(value)); }
  void Value(std::string_view key, bool value) {
    Key(key);
    Raw(value ? "true," : "false,");
  }
  template <typename T>
    requires std::is_integral_v<T> && (!std::is_same_v<T, bool>)
  void Value(std::string_view key, T value) {
    Key(key);
    char buffer[32];
    auto result = std::to_chars(buffer, buffer + sizeof(buffer), value);
    if (result.ec != std::errc{}) {
      valid_ = false;
      return;
    }
    Raw(std::string_view(buffer, size_t(result.ptr - buffer)));
    Raw(",");
  }
  template <typename T>
    requires std::is_enum_v<T>
  void Value(std::string_view key, T value) {
    Value(key, static_cast<std::underlying_type_t<T>>(value));
  }
  void End(char close, bool comma = true) {
    if (!data_.empty() && data_.back() == ',')
      data_.pop_back();
    Raw(std::string_view(&close, 1));
    if (comma)
      Raw(",");
  }
  bool Finish(std::string& output) {
    if (!valid_) {
      output.clear();
      return false;
    }
    output = std::move(data_);
    return true;
  }

 private:
  std::string data_;
  bool valid_ = true;
};

#if defined(__unix__) || defined(__APPLE__)
template <typename Write>
bool WriteAll(int fd, std::string_view data, Write write) {
  while (!data.empty()) {
    const ssize_t count = write(fd, data.data(), data.size());
    if (count < 0 && errno == EINTR)
      continue;
    if (count <= 0 || size_t(count) > data.size())
      return false;
    data.remove_prefix(size_t(count));
  }
  return true;
}
#endif
}  // namespace spirv_profile_detail

// Canonical UTF-8 JSON: fixed key/array order, integer decimal values, no spaces,
// one trailing newline. No padding, pointer, raw struct, path, or shader bytes.
inline bool SerializeSpirvTranslationProfileCanonicalJson(const SpirvTranslationProfile& p,
                                                          std::string& output) {
  using T = SPIRVShaderTranslator;
  output.clear();
  if (!p.renderer.draw_resolution_scale_x || !p.renderer.draw_resolution_scale_y ||
      p.features.max_storage_buffer_range < (128u << 20) ||
      (p.features.spirv_version != spv::Spv_1_0 && p.features.spirv_version != spv::Spv_1_3 &&
       p.features.spirv_version != spv::Spv_1_4 && p.features.spirv_version != spv::Spv_1_5))
    return false;
  spirv_profile_detail::Json j;
  j.Raw("{");
  j.Value("schema", "rex.spirv-translation-profile/v1");
  j.Value("external_sdk_compiler_receipt_required", true);
  j.Value("device_qualification",
          "actual_created_device_enabled_properties_not_support_query_not_cross_device_proof");
  j.Key("features");
  j.Raw("{");
#define REX_PROFILE_SERIALIZE(type, name) j.Value(#name, p.features.name);
  REX_SPIRV_PROFILE_FEATURES(REX_PROFILE_SERIALIZE)
#undef REX_PROFILE_SERIALIZE
  j.End('}');
  j.Key("renderer");
  j.Raw("{");
#define REX_PROFILE_RENDERER(name) j.Value(#name, p.renderer.name)
  REX_PROFILE_RENDERER(native_2x_msaa_with_attachments);
  REX_PROFILE_RENDERER(native_2x_msaa_no_attachments);
  REX_PROFILE_RENDERER(edram_fragment_shader_interlock);
  REX_PROFILE_RENDERER(draw_resolution_scale_x);
  REX_PROFILE_RENDERER(draw_resolution_scale_y);
  REX_PROFILE_RENDERER(constants_dynamic_offsets);
  REX_PROFILE_RENDERER(constants_descriptor_write_merge);
  REX_PROFILE_RENDERER(guest_shader_vertex_stages);
#undef REX_PROFILE_RENDERER
  j.End('}');
  j.Key("enabled_device");
  j.Raw("{");
#define REX_PROFILE_DEVICE(name) j.Value(#name, p.device.name)
  REX_PROFILE_DEVICE(api_version);
  REX_PROFILE_DEVICE(khr_spirv_1_4_enabled_or_promoted);
  REX_PROFILE_DEVICE(scalar_block_layout_enabled);
  REX_PROFILE_DEVICE(geometry_shader_enabled);
  REX_PROFILE_DEVICE(tessellation_shader_enabled);
  REX_PROFILE_DEVICE(vendor_id);
  REX_PROFILE_DEVICE(device_id);
  REX_PROFILE_DEVICE(driver_version);
#undef REX_PROFILE_DEVICE
  j.End('}');
  j.Value("modification_version", T::Modification::kVersion);
  j.Value("modification_bits", 64);
  j.Value("entry_point", "main");
  j.Value("specialization", "null");
  j.Value(
      "variant_stage_contract",
      "guest_stage_and_full_modification_select_vertex_fragment_tess_eval_or_memexport_compute");
  j.Value("system_constants_size", sizeof(T::SystemConstants));
  j.Value("system_constants_alignment", alignof(T::SystemConstants));
  j.Value("system_constants_vulkan_layout_requirement", "scalar_block_layout");
  j.Value("system_constants_layout_requirement_satisfied", p.device.scalar_block_layout_enabled);
  j.Key("system_fields");
  j.Raw("[");
  for (const auto& f : kSpirvProfileSystemFields) {
    j.Raw("{");
    j.Value("name", f.name);
    j.Value("offset", f.offset);
    j.Value("size", f.size);
    j.Value("scalar_type", f.scalar_type);
    j.Value("host_array_rank", f.host_array_rank);
    j.Value("extent_0", f.extent_0);
    j.Value("extent_1", f.extent_1);
    j.Value("stride_0", f.stride_0);
    j.Value("stride_1", f.stride_1);
    j.Value("guest_spirv_member", f.guest_spirv_member);
    j.Value("spirv_type", f.spirv_type);
    j.Value("spirv_array_stride", f.spirv_array_stride);
    j.End('}');
  }
  j.End(']');
  j.Key("system_flags");
  j.Raw("[");
  for (const auto& flag : kSpirvProfileSystemFlags) {
    j.Raw("{");
    j.Value("name", flag.name);
    j.Value("shift", flag.shift);
    j.Value("width", flag.width);
    j.Value("mask", flag.mask);
    j.End('}');
  }
  j.End(']');
  j.Key("descriptors");
  j.Raw("{");
  j.Value("shared_memory_and_edram_set", T::kDescriptorSetSharedMemoryAndEDRAM);
  j.Value("constants_set", T::kDescriptorSetConstants);
  j.Value("mutable_layouts_start", T::kDescriptorSetMutableLayoutsStart);
  j.Value("textures_vertex_set", T::kDescriptorSetTexturesVertex);
  j.Value("textures_pixel_set", T::kDescriptorSetTexturesPixel);
  j.Value("set_count", T::kDescriptorSetCount);
  j.Value("shared_memory_binding", 0);
  j.Value("shared_memory_descriptor_type", u32(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER));
  const u32 count_log2 =
      T::GetSharedMemoryStorageBufferCountLog2(p.features.max_storage_buffer_range);
  const u32 shared_count = 1u << count_log2, shared_range = (512u << 20) >> count_log2;
  j.Value("shared_memory_count_log2", count_log2);
  j.Value("shared_memory_descriptor_count", shared_count);
  j.Value("shared_memory_range_bytes", shared_range);
  j.Value("shared_memory_array_stride", 4);
  j.Value("shared_memory_offset_rule", "descriptor_index_times_range_bytes");
  j.Value("edram_binding_present", p.renderer.edram_fragment_shader_interlock);
  j.Value("edram_binding", 1);
  j.Value("edram_descriptor_type", u32(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER));
  j.Value("edram_descriptor_count", p.renderer.edram_fragment_shader_interlock ? 1 : 0);
  j.Value("edram_range", "whole_size_when_present");
  j.Value("edram_array_stride", 4);
  const u32 guest_stages = p.renderer.guest_shader_vertex_stages | VK_SHADER_STAGE_FRAGMENT_BIT;
  const u32 system_stages =
      guest_stages | (p.device.geometry_shader_enabled ? VK_SHADER_STAGE_GEOMETRY_BIT : 0) |
      (p.device.tessellation_shader_enabled ? VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT : 0);
  j.Value("shared_memory_stage_flags", guest_stages);
  j.Value("edram_stage_flags", u32(VK_SHADER_STAGE_FRAGMENT_BIT));
  j.Value("constant_buffer_count", T::kConstantBufferCount);
  j.Key("constant_buffers");
  j.Raw("[");
  const char* names[] = {"system", "float_vertex", "float_pixel", "bool_loop", "fetch"};
  const u32 bindings[] = {T::kConstantBufferSystem, T::kConstantBufferFloatVertex,
                          T::kConstantBufferFloatPixel, T::kConstantBufferBoolLoop,
                          T::kConstantBufferFetch};
  const u32 stages[] = {system_stages, p.renderer.guest_shader_vertex_stages,
                        VK_SHADER_STAGE_FRAGMENT_BIT, guest_stages, guest_stages};
  static_assert(std::size(bindings) == T::kConstantBufferCount);
  for (size_t i = 0; i < std::size(bindings); ++i) {
    j.Raw("{");
    j.Value("name", names[i]);
    j.Value("binding", bindings[i]);
    j.Value("count", 1);
    j.Value("descriptor_type",
            u32(p.renderer.constants_dynamic_offsets ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
                                                     : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER));
    j.Value("stage_flags",
            p.renderer.constants_dynamic_offsets || p.renderer.constants_descriptor_write_merge
                ? system_stages
                : stages[i]);
    j.End('}');
  }
  j.End(']');
  j.Value("float_constant_array_stride", 16);
  j.Value("bool_constant_offset", 0);
  j.Value("bool_constant_uvec4_count", 2);
  j.Value("loop_constant_offset", 32);
  j.Value("loop_constant_uvec4_count", 8);
  j.Value("bool_loop_array_stride", 16);
  j.Value("fetch_constant_uvec4_count", 48);
  j.Value("fetch_constant_array_stride", 16);
  j.Value("texture_binding_rule", "ordered_texture_index");
  j.Value("texture_descriptor_type", u32(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE));
  j.Value("sampler_binding_rule", "texture_count_plus_ordered_sampler_index");
  j.Value("sampler_descriptor_type", u32(VK_DESCRIPTOR_TYPE_SAMPLER));
  j.Value("texture_sampler_descriptor_count_per_binding", 1);
  j.Value("texture_vertex_stage_flags", p.renderer.guest_shader_vertex_stages);
  j.Value("texture_pixel_stage_flags", u32(VK_SHADER_STAGE_FRAGMENT_BIT));
  j.Value("texture_sampler_ordered_metadata_required_per_source", true);
  j.End('}');
  j.End('}', false);
  j.Raw("\n");
  return j.Finish(output);
}
#undef REX_SPIRV_PROFILE_FEATURES

enum class SpirvProfileExportResult {
  kSuccess,
  kInvalidProfileOrPath,
  kUnsupportedPlatform,
  kCreateFailed,
  kWriteFailed
};

// Never reopens or removes the output path after exclusive creation. On write,
// fsync, or close failure, a partial artifact may remain; inspect/remove it
// manually before retrying. This avoids path-based cleanup replacement races.
inline SpirvProfileExportResult ExportSpirvTranslationProfileExclusive(
    const SpirvTranslationProfile& profile, std::string_view path) {
  std::string json;
  if (path.empty() || path.size() > 4096 || path.find('\0') != std::string_view::npos ||
      !SerializeSpirvTranslationProfileCanonicalJson(profile, json))
    return SpirvProfileExportResult::kInvalidProfileOrPath;
#if defined(__unix__) || defined(__APPLE__)
  const std::string filename(path);
  const int fd =
      ::open(filename.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
  if (fd < 0)
    return SpirvProfileExportResult::kCreateFailed;
  struct stat created{};
  bool okay = ::fchmod(fd, 0600) == 0 && ::fstat(fd, &created) == 0 && S_ISREG(created.st_mode) &&
              (created.st_mode & 0777) == 0600;
  if (okay)
    okay = spirv_profile_detail::WriteAll(fd, json, [](int handle, const void* data, size_t bytes) {
      return ::write(handle, data, bytes);
    });
  if (okay) {
    int result;
    do {
      result = ::fsync(fd);
    } while (result < 0 && errno == EINTR);
    okay = result == 0;
  }
  if (::close(fd) != 0)
    okay = false;  // Never retry close: the fd may already be released.
  if (!okay)
    return SpirvProfileExportResult::kWriteFailed;
  return SpirvProfileExportResult::kSuccess;
#else
  return SpirvProfileExportResult::kUnsupportedPlatform;
#endif
}

}  // namespace rex::gpu
