/**
 * @file        tests/unit/gpu/spirv_profile_test.cpp
 * @brief       SPIR-V translation profile (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "rex_test.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>
#include <string>

#include "gpu/xenos/pipeline/shader/spirv_profile.h"

namespace {
using namespace rex::gpu;
using rex::u16;
using rex::u32;
using rex::u64;
using rex::u8;
namespace xenos = rex::xenos;

SpirvTranslationProfile SyntheticProfile() {
  SpirvTranslationProfile profile;
  profile.features.spirv_version = spv::Spv_1_0;
  profile.features.max_storage_buffer_range = 128u << 20;
  return profile;
}

std::string Serialize(const SpirvTranslationProfile& profile) {
  std::string result;
  REQUIRE(SerializeSpirvTranslationProfileCanonicalJson(profile, result));
  return result;
}

const SpirvProfileSystemField& Field(std::string_view name) {
  const auto found =
      std::find_if(std::begin(kSpirvProfileSystemFields), std::end(kSpirvProfileSystemFields),
                   [name](const auto& field) { return field.name == name; });
  REQUIRE(found != std::end(kSpirvProfileSystemFields));
  return *found;
}

#if defined(__unix__) || defined(__APPLE__)
struct PrivateDirectory {
  std::string path;
  PrivateDirectory() {
    char pattern[] = "/tmp/rex-spirv-profile-test-XXXXXX";
    const char* created = ::mkdtemp(pattern);
    REQUIRE(created != nullptr);
    path = created;
  }
  ~PrivateDirectory() {
    std::error_code ignored;
    std::filesystem::remove(path + "/profile.json", ignored);
    std::filesystem::remove(path + "/link.json", ignored);
    std::filesystem::remove(path, ignored);
  }
};
#endif
}  // namespace

REX_TEST_CASE("SPIRV profile canonical JSON is deterministic explicit and bounded",
              "[gpu][spirv-profile]") {
  const auto profile = SyntheticProfile();
  const auto first = Serialize(profile);
  REQUIRE(first == Serialize(profile));
  REQUIRE(first.starts_with("{\"schema\":\"rex.spirv-translation-profile/v1\","));
  REQUIRE(first.ends_with("}\n"));
  REQUIRE(first.size() < spirv_profile_detail::kMaximumJsonBytes);
  REQUIRE(first.find("\"external_sdk_compiler_receipt_required\":true") != std::string::npos);
  REQUIRE(first.find("\"system_constants_size\":512") != std::string::npos);
  REQUIRE(first.find("\"modification_version\":12") != std::string::npos);
  REQUIRE(first.find("\"specialization\":\"null\"") != std::string::npos);
  REQUIRE(first.find("\"constant_buffer_count\":5") != std::string::npos);
  REQUIRE(first.find("\"set_count\":4") != std::string::npos);
  REQUIRE(first.find("\"system_constants_layout_requirement_satisfied\":false") !=
          std::string::npos);
}

REX_TEST_CASE("SPIRV profile captures every translator feature independently",
              "[gpu][spirv-profile]") {
  using Features = SpirvTranslationProfile::Features;
  bool Features::* const fields[] = {
      &Features::full_draw_index_uint32,
      &Features::vertex_pipeline_stores_and_atomics,
      &Features::fragment_stores_and_atomics,
      &Features::clip_distance,
      &Features::cull_distance,
      &Features::image_view_format_swizzle,
      &Features::signed_zero_inf_nan_preserve_float32,
      &Features::denorm_flush_to_zero_float32,
      &Features::rounding_mode_rte_float32,
      &Features::fragment_shader_sample_interlock,
      &Features::demote_to_helper_invocation,
      &Features::sample_rate_shading,
  };
  const auto baseline = Serialize(SyntheticProfile());
  std::set<std::string> variants;
  for (auto field : fields) {
    auto profile = SyntheticProfile();
    profile.features.*field = true;
    const auto changed = Serialize(profile);
    REQUIRE(changed != baseline);
    REQUIRE(variants.insert(changed).second);
  }
  for (const u32 version : {u32(spv::Spv_1_3), u32(spv::Spv_1_4), u32(spv::Spv_1_5)}) {
    auto profile = SyntheticProfile();
    profile.features.spirv_version = version;
    REQUIRE(Serialize(profile) != baseline);
  }
}

REX_TEST_CASE("SPIRV profile distinguishes partition interlock scales and enabled qualification",
              "[gpu][spirv-profile]") {
  auto p = SyntheticProfile();
  REQUIRE(Serialize(p).find("\"shared_memory_descriptor_count\":4") != std::string::npos);
  REQUIRE(Serialize(p).find("\"shared_memory_range_bytes\":134217728") != std::string::npos);
  p.features.max_storage_buffer_range = 256u << 20;
  REQUIRE(Serialize(p).find("\"shared_memory_descriptor_count\":2") != std::string::npos);
  p.features.max_storage_buffer_range = UINT32_MAX;
  REQUIRE(Serialize(p).find("\"shared_memory_descriptor_count\":1") != std::string::npos);
  REQUIRE(Serialize(p).find("\"shared_memory_range_bytes\":536870912") != std::string::npos);
  const auto baseline = Serialize(p);
  p.renderer.edram_fragment_shader_interlock = true;
  REQUIRE(Serialize(p).find("\"edram_descriptor_count\":1") != std::string::npos);
  REQUIRE(Serialize(p) != baseline);
  p.renderer.native_2x_msaa_with_attachments = true;
  p.renderer.native_2x_msaa_no_attachments = true;
  p.renderer.draw_resolution_scale_x = 2;
  p.renderer.draw_resolution_scale_y = 3;
  p.device.scalar_block_layout_enabled = true;
  p.device.khr_spirv_1_4_enabled_or_promoted = true;
  const auto changed = Serialize(p);
  REQUIRE(changed.find("\"draw_resolution_scale_x\":2") != std::string::npos);
  REQUIRE(changed.find("\"draw_resolution_scale_y\":3") != std::string::npos);
  REQUIRE(changed.find("\"native_2x_msaa_with_attachments\":true") != std::string::npos);
  REQUIRE(changed.find("\"native_2x_msaa_no_attachments\":true") != std::string::npos);
  REQUIRE(changed.find("\"scalar_block_layout_enabled\":true") != std::string::npos);
}

REX_TEST_CASE("SPIRV profile covers all system bytes aliases guest order and array strides",
              "[gpu][spirv-profile]") {
  std::set<std::string> names;
  std::array<bool, sizeof(SPIRVShaderTranslator::SystemConstants)> covered{};
  std::set<int> guest_members;
  for (const auto& field : kSpirvProfileSystemFields) {
    REQUIRE(names.insert(field.name).second);
    REQUIRE(field.offset + field.size <= covered.size());
    for (size_t i = field.offset; i < field.offset + field.size; ++i)
      covered[i] = true;
    if (field.guest_spirv_member >= 0)
      REQUIRE(guest_members.insert(field.guest_spirv_member).second);
  }
  REQUIRE(names.size() == 42);
  REQUIRE(std::all_of(covered.begin(), covered.end(), [](bool value) { return value; }));
  REQUIRE(guest_members.size() == 36);
  REQUIRE(*guest_members.begin() == 0);
  REQUIRE(*guest_members.rbegin() == 35);
  REQUIRE(Field("user_clip_planes").offset == 28);
  REQUIRE(Field("user_clip_planes").extent_0 == 6);
  REQUIRE(Field("user_clip_planes").extent_1 == 4);
  REQUIRE(Field("user_clip_planes").spirv_array_stride == 16);
  REQUIRE(Field("texture_swizzled_signs").stride_0 == 4);
  REQUIRE(Field("texture_swizzled_signs").spirv_array_stride == 16);
  REQUIRE(Field("edram_rt_keep_mask").stride_0 == 8);
  REQUIRE(Field("edram_rt_keep_mask").spirv_array_stride == 16);
  REQUIRE(Field("vertex_index_min").guest_spirv_member == 8);
  REQUIRE(Field("tessellation_factor_range_min").guest_spirv_member == -1);
  REQUIRE(Field("edram_stencil_front").offset ==
          Field("edram_stencil_front_reference_masks").offset);
  REQUIRE(Field("edram_stencil_front").offset + 4 == Field("edram_stencil_front_func_ops").offset);
}

REX_TEST_CASE("SPIRV profile sysflag masks partition all declared bits", "[gpu][spirv-profile]") {
  u32 combined = 0;
  std::set<std::string> names;
  for (const auto& flag : kSpirvProfileSystemFlags) {
    REQUIRE(names.insert(flag.name).second);
    REQUIRE((combined & flag.mask) == 0);
    REQUIRE(flag.mask == ((1u << flag.width) - 1u) << flag.shift);
    combined |= flag.mask;
  }
  REQUIRE(combined == (1u << SPIRVShaderTranslator::kSysFlagCount) - 1u);
}

REX_TEST_CASE("SPIRV profile canonical writer encodes enums and escapes strings without locale",
              "[gpu][spirv-profile]") {
  spirv_profile_detail::Json json;
  json.Raw("{");
  json.Value("count", SPIRVShaderTranslator::kConstantBufferCount);
  json.Value("escaped", "\"\\\n");
  json.Value("boolean", false);
  json.End('}', false);
  std::string output;
  REQUIRE(json.Finish(output));
  REQUIRE(output == "{\"count\":5,\"escaped\":\"\\\"\\\\\\u000a\",\"boolean\":false}");
  spirv_profile_detail::Json too_large;
  too_large.Raw(std::string(spirv_profile_detail::kMaximumJsonBytes + 1, 'a'));
  REQUIRE_FALSE(too_large.Finish(output));
  REQUIRE(output.empty());
}

REX_TEST_CASE("SPIRV profile rejects malformed settings without emitting partial JSON",
              "[gpu][spirv-profile]") {
  for (int invalid = 0; invalid < 4; ++invalid) {
    auto p = SyntheticProfile();
    if (invalid == 0)
      p.renderer.draw_resolution_scale_x = 0;
    if (invalid == 1)
      p.renderer.draw_resolution_scale_y = 0;
    if (invalid == 2)
      p.features.spirv_version = UINT32_MAX;
    if (invalid == 3)
      p.features.max_storage_buffer_range = 1;
    std::string output = "old";
    REQUIRE_FALSE(SerializeSpirvTranslationProfileCanonicalJson(p, output));
    REQUIRE(output.empty());
  }
}

#if defined(__unix__) || defined(__APPLE__)
REX_TEST_CASE("SPIRV profile exclusive export is private complete and never overwrites",
              "[gpu][spirv-profile]") {
  PrivateDirectory directory;
  const std::string path = directory.path + "/profile.json";
  const auto profile = SyntheticProfile();
  REQUIRE(ExportSpirvTranslationProfileExclusive(profile, path) ==
          SpirvProfileExportResult::kSuccess);
  struct stat status{};
  REQUIRE(::stat(path.c_str(), &status) == 0);
  REQUIRE((status.st_mode & 0777) == 0600);
  REQUIRE(S_ISREG(status.st_mode));
  std::ifstream stream(path, std::ios::binary);
  const std::string contents((std::istreambuf_iterator<char>(stream)),
                             std::istreambuf_iterator<char>());
  REQUIRE(contents == Serialize(profile));
  REQUIRE(ExportSpirvTranslationProfileExclusive(profile, path) ==
          SpirvProfileExportResult::kCreateFailed);
  REQUIRE(::symlink(path.c_str(), (directory.path + "/link.json").c_str()) == 0);
  REQUIRE(ExportSpirvTranslationProfileExclusive(profile, directory.path + "/link.json") ==
          SpirvProfileExportResult::kCreateFailed);
  REQUIRE(
      ExportSpirvTranslationProfileExclusive(profile, directory.path + "/absent/profile.json") ==
      SpirvProfileExportResult::kCreateFailed);
  REQUIRE_FALSE(std::filesystem::exists(directory.path + "/absent"));
  REQUIRE(ExportSpirvTranslationProfileExclusive(profile, std::string("bad\0path", 8)) ==
          SpirvProfileExportResult::kInvalidProfileOrPath);
}

REX_TEST_CASE("SPIRV profile write loop retries EINTR and completes partial writes",
              "[gpu][spirv-profile]") {
  int calls = 0;
  std::string copied;
  REQUIRE(spirv_profile_detail::WriteAll(-1, "abcdef",
                                         [&](int, const void* data, size_t length) -> ssize_t {
                                           if (++calls == 1) {
                                             errno = EINTR;
                                             return -1;
                                           }
                                           const size_t count = std::min(size_t(2), length);
                                           copied.append(static_cast<const char*>(data), count);
                                           return ssize_t(count);
                                         }));
  REQUIRE(copied == "abcdef");
  REQUIRE(calls == 4);
  REQUIRE_FALSE(spirv_profile_detail::WriteAll(
      -1, "a", [](int, const void*, size_t) -> ssize_t { return 0; }));
  REQUIRE_FALSE(spirv_profile_detail::WriteAll(-1, "a", [](int, const void*, size_t) -> ssize_t {
    errno = EIO;
    return -1;
  }));
}
#endif
