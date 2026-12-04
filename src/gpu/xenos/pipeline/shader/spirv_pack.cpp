/**
 * @file        gpu/xenos/pipeline/shader/spirv_pack.cpp
 * @brief       Strict prelaunch SPIR-V pack loader (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "gpu/xenos/pipeline/shader/spirv_pack.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <nlohmann/json.hpp>
#include <rex/crypto/sha256.h>

namespace rex::gpu {
namespace {
using Json = nlohmann::json;
using Error = StrictSpirvPackError;
struct Rejected {
  Error error;
};
[[noreturn]] void Reject(Error error) {
  throw Rejected{error};
}
void Need(bool condition, Error error) {
  if (!condition)
    Reject(error);
}

bool Hex(std::string_view text, size_t length) {
  return text.size() == length && std::all_of(text.begin(), text.end(), [](char c) {
           return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
         });
}
bool SdkIdentity(std::string_view text) {
  return !text.empty() && text.size() <= 512 && std::all_of(text.begin(), text.end(), [](char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '.' ||
           c == '_' || c == ':' || c == '+' || c == '/' || c == '-';
  });
}
std::string_view View(std::span<const u8> bytes) {
  return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
}
std::string Hash(std::span<const u8> bytes) {
  return crypto::sha256(View(bytes));
}
u16 U16(std::span<const u8> bytes, size_t offset) {
  Need(offset <= bytes.size() && bytes.size() - offset >= 2, Error::kInvalidZip);
  return u16(bytes[offset]) | (u16(bytes[offset + 1]) << 8);
}
u32 U32(std::span<const u8> bytes, size_t offset) {
  Need(offset <= bytes.size() && bytes.size() - offset >= 4, Error::kInvalidZip);
  return u32(bytes[offset]) | (u32(bytes[offset + 1]) << 8) | (u32(bytes[offset + 2]) << 16) |
         (u32(bytes[offset + 3]) << 24);
}
std::span<const u8> Slice(std::span<const u8> bytes, size_t offset, size_t count) {
  Need(offset <= bytes.size() && count <= bytes.size() - offset, Error::kInvalidZip);
  return bytes.subspan(offset, count);
}
constexpr auto CrcTable() {
  std::array<u32, 256> table{};
  for (u32 i = 0; i < table.size(); ++i) {
    u32 crc = i;
    for (unsigned bit = 0; bit < 8; ++bit)
      crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1)));
    table[i] = crc;
  }
  return table;
}
u32 Crc(std::span<const u8> bytes) {
  static constexpr auto table = CrcTable();
  u32 crc = ~u32(0);
  for (u8 byte : bytes)
    crc = (crc >> 8) ^ table[(crc ^ byte) & 255];
  return ~crc;
}
bool MemberName(std::string_view name) {
  return name == "manifest.json" || name == "profile.json" ||
         (name.size() == 74 && name.starts_with("spirv/") && name.ends_with(".spv") &&
          Hex(name.substr(6, 64), 64));
}
using Members = std::map<std::string, std::span<const u8>>;
Members ParseZip(std::span<const u8> archive) {
  Need(archive.size() >= 22, Error::kInvalidZip);
  const size_t end = archive.size() - 22;
  Need(U32(archive, end) == 0x06054B50 && !U16(archive, end + 4) && !U16(archive, end + 6) &&
           !U16(archive, end + 20),
       Error::kInvalidZip);
  const size_t count = U16(archive, end + 10), central_size = U32(archive, end + 12);
  const size_t central_offset = U32(archive, end + 16);
  Need(count >= 3 && count <= StrictSpirvPack::kMaximumMembers && count == U16(archive, end + 8) &&
           central_offset <= end && central_size == end - central_offset,
       Error::kInvalidZip);
  Members members;
  std::vector<std::pair<size_t, size_t>> extents;
  std::vector<std::pair<std::span<const u8>, u32>> checksums;
  size_t cursor = central_offset;
  for (size_t i = 0; i < count; ++i) {
    Need(cursor <= end && end - cursor >= 46 && U32(archive, cursor) == 0x02014B50,
         Error::kInvalidZip);
    const u16 flags = U16(archive, cursor + 8), compression = U16(archive, cursor + 10);
    const size_t size = U32(archive, cursor + 24), compressed_size = U32(archive, cursor + 20);
    const size_t name_size = U16(archive, cursor + 28), extra = U16(archive, cursor + 30);
    const size_t comment = U16(archive, cursor + 32), local = U32(archive, cursor + 42);
    Need(U16(archive, cursor + 6) == 20 && flags == 0 && compression == 0 &&
             compressed_size == size && size != UINT32_MAX && local != UINT32_MAX && !extra &&
             !comment && !U16(archive, cursor + 34) && !U16(archive, cursor + 36) &&
             U32(archive, cursor + 38) == (u32(0100600) << 16),
         Error::kInvalidZip);
    Need(name_size <= 74 && name_size <= end - cursor - 46, Error::kInvalidZip);
    const std::string name(View(Slice(archive, cursor + 46, name_size)));
    Need(MemberName(name), Error::kInvalidZip);
    const size_t limit = name == "manifest.json"  ? StrictSpirvPack::kMaximumManifestBytes
                         : name == "profile.json" ? StrictSpirvPack::kMaximumProfileBytes
                                                  : SPIRVShader::kMaxImportBinaryBytes;
    Need(size && size <= limit, Error::kResourceLimit);
    Need(
        local < central_offset && central_offset - local >= 30 && U32(archive, local) == 0x04034B50,
        Error::kInvalidZip);
    Need(U16(archive, local + 4) == 20 && U16(archive, local + 6) == flags &&
             U16(archive, local + 8) == compression &&
             U16(archive, local + 10) == U16(archive, cursor + 12) &&
             U16(archive, local + 12) == U16(archive, cursor + 14) &&
             U32(archive, local + 14) == U32(archive, cursor + 16) &&
             U32(archive, local + 18) == compressed_size && U32(archive, local + 22) == size &&
             U16(archive, local + 26) == name_size && !U16(archive, local + 28),
         Error::kInvalidZip);
    Need(name_size <= central_offset - local - 30, Error::kInvalidZip);
    const size_t body = local + 30 + name_size;
    Need(View(Slice(archive, local + 30, name_size)) == name && size <= central_offset - body,
         Error::kInvalidZip);
    const auto data = Slice(archive, body, size);
    Need(members.emplace(name, data).second, Error::kInvalidZip);
    extents.emplace_back(local, body + size);
    checksums.emplace_back(data, U32(archive, cursor + 16));
    cursor += 46 + name_size;
  }
  Need(cursor == end, Error::kInvalidZip);
  std::sort(extents.begin(), extents.end());
  size_t next = 0;
  for (auto [begin, finish] : extents) {
    Need(begin == next, Error::kInvalidZip);  // No overlap, gaps, SFX or hidden local entries.
    next = finish;
  }
  Need(next == central_offset, Error::kInvalidZip);
  // Only now may payload scanning begin. Without this ordering, many nested
  // local records can alias the same body and multiply CRC work far beyond the
  // archive bound. A complete disjoint partition bounds this pass by its size.
  for (const auto& [data, expected] : checksums)
    Need(Crc(data) == expected, Error::kInvalidZipChecksum);
  return members;
}

Json ParseJson(std::string_view bytes) {
  std::vector<std::set<std::string>> keys;
  size_t events = 0;
  auto callback = [&keys, &events](int depth, Json::parse_event_t event, Json& value) {
    Need(depth >= 0 && size_t(depth) <= StrictSpirvPack::kMaximumJsonDepth && ++events <= 2000000,
         Error::kResourceLimit);
    if (event == Json::parse_event_t::object_start)
      keys.emplace_back();
    if (event == Json::parse_event_t::key)
      Need(!keys.empty() && keys.back().insert(value.get<std::string>()).second,
           Error::kInvalidJson);
    if (event == Json::parse_event_t::object_end) {
      Need(!keys.empty(), Error::kInvalidJson);
      keys.pop_back();
    }
    return true;
  };
  auto json = Json::parse(bytes, callback);
  Need(json.is_object(), Error::kInvalidJson);
  return json;
}
void Fields(const Json& json, std::initializer_list<std::string_view> fields) {
  Need(json.is_object() && json.size() == fields.size(), Error::kManifestMismatch);
  for (auto field : fields)
    Need(json.contains(std::string(field)), Error::kManifestMismatch);
}
std::string Text(const Json& json, const char* key, size_t maximum = 512) {
  Need(json.contains(key) && json.at(key).is_string(), Error::kManifestMismatch);
  auto value = json.at(key).get<std::string>();
  Need(!value.empty() && value.size() <= maximum, Error::kManifestMismatch);
  return value;
}
u32 Number(const Json& json, const char* key, u32 maximum = UINT32_MAX) {
  Need(json.contains(key) && json.at(key).is_number_unsigned(), Error::kManifestMismatch);
  const u64 value = json.at(key).get<u64>();
  Need(value <= maximum, Error::kManifestMismatch);
  return u32(value);
}
bool Boolean(const Json& json, const char* key) {
  Need(json.contains(key) && json.at(key).is_boolean(), Error::kManifestMismatch);
  return json.at(key).get<bool>();
}
std::string HashText(const Json& json, const char* key) {
  auto text = Text(json, key, 64);
  Need(Hex(text, 64), Error::kManifestMismatch);
  return text;
}
std::string TargetEnvironment(const Json& profile) {
  Need(Text(profile, "schema") == "rex.spirv-translation-profile/v1" &&
           Boolean(profile, "external_sdk_compiler_receipt_required"),
       Error::kProfileMismatch);
  const auto& device = profile.at("enabled_device");
  const auto& features = profile.at("features");
  Need(Boolean(device, "scalar_block_layout_enabled") &&
           !Boolean(profile.at("renderer"), "edram_fragment_shader_interlock"),
       Error::kProfileMismatch);
  const u32 api = Number(device, "api_version"), version = Number(features, "spirv_version");
  const u32 minor = (api >> 12) & 0x3FF;
  Need(!(api >> 29) && ((api >> 22) & 0x7F) == 1 && minor >= 1 &&
           (version == 0x10000 || version == 0x10300 || version == 0x10400 || version == 0x10500),
       Error::kProfileMismatch);
  Need(version < 0x10400 || Boolean(device, "khr_spirv_1_4_enabled_or_promoted"),
       Error::kProfileMismatch);
  if (minor == 1 && version >= 0x10400) {
    Need(version == 0x10400, Error::kProfileMismatch);
    return "vulkan1.1spv1.4";
  }
  return minor >= 3 ? "vulkan1.3" : minor == 2 ? "vulkan1.2" : "vulkan1.1";
}
void Description(const Json& description, std::string_view sdk, std::string_view profile,
                 const std::string& profile_hash, const std::string& environment) {
  Fields(description, {"schema", "backend", "sdk_identity", "profile_canonical", "profile_sha256",
                       "target_env", "required_features", "supported_stages", "scope"});
  Need(Text(description, "schema") == "thp8.shader-translator/v2" &&
           Text(description, "backend") == "vulkan" &&
           Text(description, "scope") == "ordinary_vertex_fragment_no_memexport_no_interlock" &&
           Text(description, "target_env") == environment &&
           description.at("required_features") == Json::array({"scalarBlockLayout"}) &&
           description.at("supported_stages") == Json::array({"vertex", "pixel"}),
       Error::kManifestMismatch);
  Need(Text(description, "sdk_identity") == sdk, Error::kSdkIdentityMismatch);
  Need(Text(description, "profile_canonical", StrictSpirvPack::kMaximumProfileBytes) == profile &&
           HashText(description, "profile_sha256") == profile_hash,
       Error::kProfileMismatch);
}
SPIRVShader::OwnedSpirvImport Metadata(const Json& row) {
  SPIRVShader::OwnedSpirvImport payload;
  const auto& textures = row.at("texture_bindings");
  const auto& samplers = row.at("sampler_bindings");
  Need(textures.is_array() && textures.size() <= SPIRVShader::kMaxImportTextureBindings &&
           samplers.is_array() && samplers.size() <= SPIRVShader::kMaxImportSamplerBindings,
       Error::kInvalidVariant);
  payload.texture_bindings.reserve(textures.size());
  payload.sampler_bindings.reserve(samplers.size());
  for (const auto& texture : textures) {
    Fields(texture, {"fetch_constant", "dimension", "is_signed"});
    payload.texture_bindings.push_back({Number(texture, "fetch_constant", 31),
                                        Number(texture, "dimension", 3),
                                        Number(texture, "is_signed", 1)});
  }
  for (const auto& sampler : samplers) {
    Fields(sampler, {"fetch_constant", "mag_filter", "min_filter", "mip_filter", "aniso_filter"});
    payload.sampler_bindings.push_back(
        {Number(sampler, "fetch_constant", 31), Number(sampler, "mag_filter", 3),
         Number(sampler, "min_filter", 3), Number(sampler, "mip_filter", 3),
         Number(sampler, "aniso_filter", 7)});
  }
  payload.used_texture_mask = Number(row, "used_texture_mask");
  return payload;
}
bool Arguments(std::string_view hash, std::string_view sdk, std::string_view profile) {
  return Hex(hash, 64) && SdkIdentity(sdk) && !profile.empty() &&
         profile.size() <= StrictSpirvPack::kMaximumProfileBytes;
}
}  // namespace

const StrictSpirvPack::Variant* StrictSpirvPack::Find(std::string_view source,
                                                      xenos::ShaderType stage,
                                                      u64 modification) const noexcept {
  const auto found = variants_.find(std::tuple{source, stage, modification});
  return found == variants_.end() ? nullptr : &found->second;
}

StrictSpirvPackLoadResult LoadStrictSpirvPackBytes(std::span<const u8> archive,
                                                   std::string_view expected_hash,
                                                   std::string_view expected_sdk,
                                                   std::string_view live_profile) {
  try {
    Need(Arguments(expected_hash, expected_sdk, live_profile), Error::kInvalidArguments);
    Need(archive.size() <= StrictSpirvPack::kMaximumArchiveBytes, Error::kResourceLimit);
    Need(Hash(archive) == expected_hash, Error::kArchiveHashMismatch);
    const auto members = ParseZip(archive);
    Need(members.contains("manifest.json") && members.contains("profile.json"),
         Error::kManifestMismatch);
    const auto profile_bytes = members.at("profile.json");
    Need(View(profile_bytes) == live_profile, Error::kProfileMismatch);
    const auto profile = ParseJson(live_profile);
    const auto environment = TargetEnvironment(profile), profile_hash = Hash(profile_bytes);
    const auto manifest = ParseJson(View(members.at("manifest.json")));
    Fields(manifest, {"schema", "media_sha256", "sdk_identity", "profile_member", "profile_sha256",
                      "profile_size", "translator", "translator_sha256", "validator_sha256",
                      "target_env", "validation_flags", "coverage", "variants"});
    Need(Text(manifest, "schema") == "thp8.shader-pack/v2" &&
             Text(manifest, "coverage") == "declared_variants_only" &&
             Text(manifest, "target_env") == environment &&
             manifest.at("validation_flags") == Json::array({"--scalar-block-layout"}),
         Error::kManifestMismatch);
    Need(Text(manifest, "sdk_identity") == expected_sdk, Error::kSdkIdentityMismatch);
    Need(Text(manifest, "profile_member") == "profile.json" &&
             Number(manifest, "profile_size", StrictSpirvPack::kMaximumProfileBytes) ==
                 profile_bytes.size() &&
             HashText(manifest, "profile_sha256") == profile_hash,
         Error::kProfileMismatch);
    HashText(manifest, "translator_sha256");
    HashText(manifest, "validator_sha256");
    Description(manifest.at("translator"), expected_sdk, live_profile, profile_hash, environment);
    const auto& rows = manifest.at("variants");
    Need(rows.is_array() && !rows.empty() && rows.size() <= StrictSpirvPack::kMaximumVariants,
         Error::kResourceLimit);
    auto pack = std::make_shared<StrictSpirvPack>();
    pack->archive_sha256_ = expected_hash;
    pack->profile_sha256_ = profile_hash;
    pack->sdk_identity_ = expected_sdk;
    pack->media_sha256_ = HashText(manifest, "media_sha256");
    std::set<std::string> used_members{"profile.json", "manifest.json"}, checked_modules;
    std::map<std::string, std::shared_ptr<const SPIRVShader::OwnedSpirvImport>> payloads;
    std::map<std::pair<std::string, xenos::ShaderType>, std::string> source_metadata;
    size_t validation_bytes = 0;
    for (const auto& row : rows) {
      Fields(row, {"schema", "sha256", "stage", "modification", "endian", "profile_sha256",
                   "sdk_identity", "output_sha256", "size", "texture_bindings", "sampler_bindings",
                   "used_texture_mask", "member"});
      Need(Text(row, "schema") == "thp8.shader-variant/v2" && Text(row, "endian") == "little",
           Error::kInvalidVariant);
      const auto source = HashText(row, "sha256"), stage_text = Text(row, "stage");
      Need(stage_text == "vertex" || stage_text == "pixel", Error::kInvalidVariant);
      const auto stage =
          stage_text == "vertex" ? xenos::ShaderType::kVertex : xenos::ShaderType::kPixel;
      const auto mod_text = Text(row, "modification", 16);
      Need(Hex(mod_text, 16), Error::kInvalidVariant);
      u64 modification = 0;
      const auto parsed = std::from_chars(mod_text.data(), mod_text.data() + 16, modification, 16);
      Need(parsed.ec == std::errc{} && parsed.ptr == mod_text.data() + 16, Error::kInvalidVariant);
      Need((stage != xenos::ShaderType::kVertex || !(modification >> 32)) &&
               (stage != xenos::ShaderType::kPixel || !(modification >> 49)),
           Error::kInvalidVariant);
      static_assert(SPIRVShaderTranslator::Modification::kVersion == 12);
      const SPIRVShaderTranslator::Modification mod(modification);
      if (stage == xenos::ShaderType::kVertex) {
        Need(mod.vertex.dynamic_addressable_register_count <= 128 &&
                 mod.vertex.user_clip_plane_count <= 6 &&
                 (!mod.GetVertexClipDistanceCount() ||
                  Boolean(profile.at("features"), "clip_distance")) &&
                 (!mod.GetVertexCullDistanceCount() ||
                  Boolean(profile.at("features"), "cull_distance")),
             Error::kInvalidVariant);
      } else {
        Need(mod.pixel.dynamic_addressable_register_count <= 128 &&
                 u32(mod.pixel.depth_stencil_mode) <= 3,
             Error::kInvalidVariant);
      }
      Need(Text(row, "sdk_identity") == expected_sdk, Error::kSdkIdentityMismatch);
      Need(HashText(row, "profile_sha256") == profile_hash, Error::kProfileMismatch);
      const auto output_hash = HashText(row, "output_sha256"), member = Text(row, "member", 74);
      Need(member == "spirv/" + output_hash + ".spv" && members.contains(member),
           Error::kInvalidVariant);
      const auto binary = members.at(member);
      Need(Number(row, "size", SPIRVShader::kMaxImportBinaryBytes) == binary.size(),
           Error::kInvalidVariant);
      Need(binary.size() <= StrictSpirvPack::kMaximumValidationBytes - validation_bytes,
           Error::kResourceLimit);
      validation_bytes += binary.size();
      if (checked_modules.insert(member).second)
        Need(Hash(binary) == output_hash, Error::kMemberHashMismatch);
      Need(binary.size() >= 20 && U32(binary, 4) == Number(profile.at("features"), "spirv_version"),
           Error::kInvalidImport);
      auto payload = Metadata(row);
      const Json binding_json = {{"texture_bindings", row.at("texture_bindings")},
                                 {"sampler_bindings", row.at("sampler_bindings")},
                                 {"used_texture_mask", row.at("used_texture_mask")}};
      const std::string binding_key = binding_json.dump();
      const auto [previous, inserted] =
          source_metadata.emplace(std::pair{source, stage}, binding_key);
      Need(inserted || previous->second == binding_key, Error::kInvalidVariant);
      const auto payload_key = output_hash + ":" + binding_key;
      auto existing = payloads.find(payload_key);
      std::shared_ptr<const SPIRVShader::OwnedSpirvImport> owned;
      if (existing == payloads.end()) {
        const size_t bytes =
            binary.size() +
            payload.texture_bindings.size() * sizeof(SPIRVShader::ImportTextureBinding) +
            payload.sampler_bindings.size() * sizeof(SPIRVShader::ImportSamplerBinding);
        Need(bytes <= StrictSpirvPack::kMaximumOwnedPayloadBytes - pack->owned_payload_bytes_,
             Error::kResourceLimit);
        payload.binary.assign(binary.begin(), binary.end());
        Need(SPIRVShader::ValidateOwnedImport(payload, stage, modification) ==
                 SPIRVShader::ImportResult::kValid,
             Error::kInvalidImport);
        pack->owned_payload_bytes_ += bytes;
        owned = std::make_shared<const SPIRVShader::OwnedSpirvImport>(std::move(payload));
        payloads.emplace(payload_key, owned);
      } else {
        owned = existing->second;
        // Stage and full modification still qualify every aliased declaration.
        Need(SPIRVShader::ValidateOwnedImport(*owned, stage, modification) ==
                 SPIRVShader::ImportResult::kValid,
             Error::kInvalidImport);
      }
      Need(pack->variants_
               .emplace(StrictSpirvPack::Key{source, stage, modification},
                        StrictSpirvPack::Variant{source, stage, modification, std::move(owned)})
               .second,
           Error::kInvalidVariant);
      used_members.insert(member);
    }
    Need(used_members.size() == members.size(), Error::kManifestMismatch);
    return {std::move(pack), Error::kNone};
  } catch (const Rejected& error) {
    return {nullptr, error.error};
  } catch (const Json::exception&) {
    return {nullptr, Error::kInvalidJson};
  } catch (const std::bad_alloc&) {
    return {nullptr, Error::kResourceLimit};
  } catch (...) {
    return {nullptr, Error::kInternalFailure};
  }
}

StrictSpirvPackLoadResult LoadStrictSpirvPack(const std::filesystem::path& path,
                                              std::string_view expected_hash,
                                              std::string_view expected_sdk,
                                              std::string_view live_profile) {
  if (!Arguments(expected_hash, expected_sdk, live_profile))
    return {nullptr, Error::kInvalidArguments};
  try {
#if defined(__unix__) || defined(__APPLE__)
    // Bind one regular-file descriptor before sizing or reading. O_NONBLOCK
    // prevents a FIFO/device path from turning bounded loading into a wait.
    struct Descriptor {
      int value = -1;
      ~Descriptor() {
        if (value >= 0)
          ::close(value);
      }
    } file;
    file.value = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (file.value < 0)
      return {nullptr, Error::kReadFailed};
    struct stat info{};
    if (::fstat(file.value, &info) || !S_ISREG(info.st_mode) || info.st_size < 0)
      return {nullptr, Error::kReadFailed};
    if (u64(info.st_size) > StrictSpirvPack::kMaximumArchiveBytes)
      return {nullptr, Error::kResourceLimit};
    std::vector<u8> bytes(static_cast<size_t>(info.st_size));
    size_t read_bytes = 0;
    while (read_bytes < bytes.size()) {
      const ssize_t count =
          ::read(file.value, bytes.data() + read_bytes, bytes.size() - read_bytes);
      if (count < 0 && errno == EINTR)
        continue;
      if (count <= 0)
        return {nullptr, Error::kReadFailed};
      read_bytes += size_t(count);
    }
    u8 extra = 0;
    ssize_t count;
    do {
      count = ::read(file.value, &extra, 1);
    } while (count < 0 && errno == EINTR);
    if (count != 0)
      return {nullptr, Error::kReadFailed};
    const int fd = file.value;
    file.value = -1;
    if (::close(fd))
      return {nullptr, Error::kReadFailed};
    return LoadStrictSpirvPackBytes(bytes, expected_hash, expected_sdk, live_profile);
#else
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file)
      return {nullptr, Error::kReadFailed};
    const auto size = file.tellg();
    if (size < 0)
      return {nullptr, Error::kReadFailed};
    if (u64(size) > StrictSpirvPack::kMaximumArchiveBytes)
      return {nullptr, Error::kResourceLimit};
    std::vector<u8> bytes(static_cast<size_t>(size));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(bytes.data()), size) ||
        file.peek() != std::char_traits<char>::eof())
      return {nullptr, Error::kReadFailed};
    return LoadStrictSpirvPackBytes(bytes, expected_hash, expected_sdk, live_profile);
#endif
  } catch (const std::bad_alloc&) {
    return {nullptr, Error::kResourceLimit};
  } catch (...) {
    return {nullptr, Error::kReadFailed};
  }
}

}  // namespace rex::gpu
