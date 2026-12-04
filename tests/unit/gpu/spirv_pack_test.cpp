/**
 * @file        tests/unit/gpu/spirv_pack_test.cpp
 * @brief       Strict SPIR-V pack loader (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "rex_test.h"

#include <algorithm>
#include <array>
#include <thread>
#include <nlohmann/json.hpp>
#include <rex/crypto/sha256.h>
#include "gpu/xenos/pipeline/shader/spirv_pack.h"

namespace {
using namespace rex::gpu;
using rex::u16;
using rex::u32;
using rex::u64;
using rex::u8;
namespace xenos = rex::xenos;
using Json = nlohmann::json;
using Bytes = std::vector<u8>;
using Error = StrictSpirvPackError;
static_assert(noexcept(std::declval<const StrictSpirvPack&>().Find(std::string_view{},
                                                                   xenos::ShaderType::kVertex,
                                                                   u64(0))));
const std::string kSdk = "synthetic-owner-qualified-receipt";
const std::string kSource(64, 'a');

std::string Hash(const Bytes& bytes) {
  return rex::crypto::sha256({reinterpret_cast<const char*>(bytes.data()), bytes.size()});
}
Bytes Text(std::string_view text) {
  return {text.begin(), text.end()};
}
void Add16(Bytes& bytes, u16 value) {
  bytes.push_back(u8(value));
  bytes.push_back(u8(value >> 8));
}
void Add32(Bytes& bytes, u32 value) {
  Add16(bytes, u16(value));
  Add16(bytes, u16(value >> 16));
}
void Set16(Bytes& bytes, size_t offset, u16 value) {
  bytes[offset] = u8(value);
  bytes[offset + 1] = u8(value >> 8);
}
void Set32(Bytes& bytes, size_t offset, u32 value) {
  Set16(bytes, offset, u16(value));
  Set16(bytes, offset + 2, u16(value >> 16));
}
u32 Crc(const Bytes& bytes) {
  u32 crc = UINT32_MAX;
  for (u8 byte : bytes) {
    crc ^= byte;
    for (unsigned bit = 0; bit < 8; ++bit)
      crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1)));
  }
  return ~crc;
}
Bytes Module(bool pixel = false) {
  Bytes bytes;
  // Authored tiny ordinary shader fixture, no owner microcode or translated body.
  const u32 words[] = {0x07230203,
                       0x10500,
                       0,
                       5,
                       0,
                       (2u << 16) | 17,
                       1,
                       (3u << 16) | 14,
                       0,
                       1,
                       (5u << 16) | 15,
                       pixel ? 4u : 0u,
                       3,
                       0x6E69616D,
                       0,
                       (2u << 16) | 19,
                       1,
                       (3u << 16) | 33,
                       2,
                       1,
                       (5u << 16) | 54,
                       1,
                       3,
                       0,
                       2,
                       (2u << 16) | 248,
                       4,
                       (1u << 16) | 253,
                       (1u << 16) | 56};
  for (auto word : words)
    Add32(bytes, word);
  return bytes;
}
// Synthetic live-profile test seam: production callers provide a complete SDK
// canonical capture. These loader tests qualify exact-byte binding, not device
// provenance, full ABI reflection or a real offline spirv-val invocation.
std::string Profile() {
  return Json{{"schema", "rex.spirv-translation-profile/v1"},
              {"external_sdk_compiler_receipt_required", true},
              {"features", {{"spirv_version", 0x10500u}}},
              {"renderer", {{"edram_fragment_shader_interlock", false}}},
              {"enabled_device",
               {{"api_version", (1u << 22) | (3u << 12)},
                {"scalar_block_layout_enabled", true},
                {"khr_spirv_1_4_enabled_or_promoted", true}}}}
             .dump() +
         "\n";
}
struct Archive {
  Bytes bytes;
  size_t central = 0;
  std::vector<size_t> central_rows, local_rows;
};
Archive Zip(const std::vector<std::pair<std::string, Bytes>>& members) {
  Archive result;
  auto& bytes = result.bytes;
  for (const auto& [name, data] : members) {
    result.local_rows.push_back(bytes.size());
    Add32(bytes, 0x04034B50);
    Add16(bytes, 20);
    Add16(bytes, 0);
    Add16(bytes, 0);
    Add16(bytes, 0);
    Add16(bytes, 33);
    Add32(bytes, Crc(data));
    Add32(bytes, u32(data.size()));
    Add32(bytes, u32(data.size()));
    Add16(bytes, u16(name.size()));
    Add16(bytes, 0);
    bytes.insert(bytes.end(), name.begin(), name.end());
    bytes.insert(bytes.end(), data.begin(), data.end());
  }
  result.central = bytes.size();
  for (size_t i = 0; i < members.size(); ++i) {
    const auto& [name, data] = members[i];
    result.central_rows.push_back(bytes.size());
    Add32(bytes, 0x02014B50);
    Add16(bytes, 0x314);
    Add16(bytes, 20);
    Add16(bytes, 0);
    Add16(bytes, 0);
    Add16(bytes, 0);
    Add16(bytes, 33);
    Add32(bytes, Crc(data));
    Add32(bytes, u32(data.size()));
    Add32(bytes, u32(data.size()));
    Add16(bytes, u16(name.size()));
    Add16(bytes, 0);
    Add16(bytes, 0);
    Add16(bytes, 0);
    Add16(bytes, 0);
    Add32(bytes, u32(0100600) << 16);
    Add32(bytes, u32(result.local_rows[i]));
    bytes.insert(bytes.end(), name.begin(), name.end());
  }
  const size_t central_size = bytes.size() - result.central;
  Add32(bytes, 0x06054B50);
  Add16(bytes, 0);
  Add16(bytes, 0);
  Add16(bytes, u16(members.size()));
  Add16(bytes, u16(members.size()));
  Add32(bytes, u32(central_size));
  Add32(bytes, u32(result.central));
  Add16(bytes, 0);
  return result;
}
struct Fixture {
  std::string profile = Profile();
  Bytes module = Module();
  Json manifest;
  Fixture() {
    const auto profile_hash = rex::crypto::sha256(profile), output_hash = Hash(module);
    Json row = {{"schema", "thp8.shader-variant/v2"},
                {"sha256", kSource},
                {"stage", "vertex"},
                {"modification", "0000000000000000"},
                {"endian", "little"},
                {"profile_sha256", profile_hash},
                {"sdk_identity", kSdk},
                {"output_sha256", output_hash},
                {"size", module.size()},
                {"texture_bindings", Json::array()},
                {"sampler_bindings", Json::array()},
                {"used_texture_mask", 0u},
                {"member", "spirv/" + output_hash + ".spv"}};
    Json description = {{"schema", "thp8.shader-translator/v2"},
                        {"backend", "vulkan"},
                        {"sdk_identity", kSdk},
                        {"profile_canonical", profile},
                        {"profile_sha256", profile_hash},
                        {"target_env", "vulkan1.3"},
                        {"required_features", {"scalarBlockLayout"}},
                        {"supported_stages", {"vertex", "pixel"}},
                        {"scope", "ordinary_vertex_fragment_no_memexport_no_interlock"}};
    manifest = {{"schema", "thp8.shader-pack/v2"},
                {"media_sha256", std::string(64, 'b')},
                {"sdk_identity", kSdk},
                {"profile_member", "profile.json"},
                {"profile_sha256", profile_hash},
                {"profile_size", profile.size()},
                {"translator", description},
                {"translator_sha256", std::string(64, 'c')},
                {"validator_sha256", std::string(64, 'd')},
                {"target_env", "vulkan1.3"},
                {"validation_flags", {"--scalar-block-layout"}},
                {"coverage", "declared_variants_only"},
                {"variants", Json::array({row})}};
  }
  std::vector<std::pair<std::string, Bytes>> Members() const {
    return {{"manifest.json", Text(manifest.dump() + "\n")},
            {"profile.json", Text(profile)},
            {"spirv/" + Hash(module) + ".spv", module}};
  }
  Archive Build() const { return Zip(Members()); }
  StrictSpirvPackLoadResult Load(const Archive& archive) const {
    return LoadStrictSpirvPackBytes(archive.bytes, Hash(archive.bytes), kSdk, profile);
  }
};
}  // namespace

REX_TEST_CASE("Owner qualified SPIR-V pack owns immutable identities and payloads",
              "[gpu][spirv-pack]") {
  Fixture fixture;
  auto archive = fixture.Build();
  const auto expected_hash = Hash(archive.bytes);
  auto loaded = fixture.Load(archive);
  REQUIRE(loaded);
  CHECK(loaded.error == Error::kNone);
  CHECK(loaded.pack->variant_count() == 1);
  CHECK(loaded.pack->archive_sha256() == expected_hash);
  CHECK(loaded.pack->profile_sha256() == rex::crypto::sha256(fixture.profile));
  CHECK(loaded.pack->sdk_identity() == kSdk);
  CHECK(loaded.pack->media_sha256() == std::string(64, 'b'));
  auto* variant = loaded.pack->Find(kSource, xenos::ShaderType::kVertex, 0);
  REQUIRE(variant);
  REQUIRE(variant->payload);
  archive.bytes.clear();
  CHECK(variant->payload->binary == fixture.module);
  CHECK(loaded.pack->Find(kSource, xenos::ShaderType::kVertex, 1) == nullptr);
  CHECK(loaded.pack->Find(kSource, xenos::ShaderType::kPixel, 0) == nullptr);
  CHECK(loaded.pack->Find(std::string(64, 'f'), xenos::ShaderType::kVertex, 0) == nullptr);
  std::array<std::thread, 4> readers;
  std::atomic<bool> okay{true};
  for (auto& reader : readers)
    reader = std::thread([&] {
      for (size_t i = 0; i < 1000; ++i)
        if (loaded.pack->Find(kSource, xenos::ShaderType::kVertex, 0) != variant)
          okay = false;
    });
  for (auto& reader : readers)
    reader.join();
  CHECK(okay.load());
}

REX_TEST_CASE("SPIR-V pack pins external hash SDK identity and exact live profile",
              "[gpu][spirv-pack]") {
  Fixture f;
  const auto archive = f.Build();
  CHECK(LoadStrictSpirvPackBytes(archive.bytes, std::string(64, '0'), kSdk, f.profile).error ==
        Error::kArchiveHashMismatch);
  CHECK(LoadStrictSpirvPackBytes(archive.bytes, Hash(archive.bytes), "other", f.profile).error ==
        Error::kSdkIdentityMismatch);
  CHECK(LoadStrictSpirvPackBytes(archive.bytes, Hash(archive.bytes), kSdk, f.profile + " ").error ==
        Error::kProfileMismatch);
  CHECK(LoadStrictSpirvPackBytes(archive.bytes, "bad", kSdk, f.profile).error ==
        Error::kInvalidArguments);
  CHECK(LoadStrictSpirvPackBytes(archive.bytes, Hash(archive.bytes), "", f.profile).error ==
        Error::kInvalidArguments);
  CHECK(LoadStrictSpirvPackBytes(archive.bytes, Hash(archive.bytes), kSdk, "").error ==
        Error::kInvalidArguments);
}

REX_TEST_CASE("SPIR-V pack rejects malformed ZIP header variants and framing",
              "[gpu][spirv-pack]") {
  Fixture f;
  const auto original = f.Build();
  for (unsigned fault = 0; fault < 24; ++fault) {
    auto archive = original;
    const size_t central = archive.central_rows[0], local = archive.local_rows[0],
                 end = archive.bytes.size() - 22;
    switch (fault) {
      case 0:
        Set32(archive.bytes, end, 0);
        break;
      case 1:
        Set16(archive.bytes, end + 4, 1);
        break;
      case 2:
        Set16(archive.bytes, end + 8, 1);
        break;
      case 3:
        Set16(archive.bytes, end + 10, 65535);
        break;
      case 4:
        Set16(archive.bytes, end + 20, 1);
        break;
      case 5:
        Set32(archive.bytes, end + 12, UINT32_MAX);
        break;
      case 6:
        Set32(archive.bytes, end + 16, UINT32_MAX);
        break;
      case 7:
        Set16(archive.bytes, central + 8, 1);
        break;
      case 8:
        Set16(archive.bytes, central + 8, 8);
        break;
      case 9:
        Set16(archive.bytes, central + 10, 8);
        break;
      case 10:
        Set16(archive.bytes, central + 30, 20);
        break;
      case 11:
        Set32(archive.bytes, central + 20, UINT32_MAX);
        break;
      case 12:
        Set32(archive.bytes, central + 42, UINT32_MAX);
        break;
      case 13:
        Set16(archive.bytes, local + 6, 8);
        break;
      case 14:
        Set16(archive.bytes, local + 8, 8);
        break;
      case 15:
        Set32(archive.bytes, local + 18, UINT32_MAX);
        break;
      case 16:
        Set32(archive.bytes, local + 22, 1);
        break;
      case 17:
        Set16(archive.bytes, local + 28, 20);
        break;
      case 18:
        archive.bytes[local + 30] ^= 1;
        break;
      case 19:
        archive.bytes[local + 30 + 13] ^= 1;
        break;
      case 20:
        Set32(archive.bytes, archive.central_rows[1] + 42, u32(local));
        break;
      case 21:
        archive.bytes.push_back(0);
        break;
      case 22:
        Set32(archive.bytes, central + 38, u32(0120600) << 16);
        break;
      case 23:
        Set16(archive.bytes, central + 6, 45);
        break;
    }
    INFO("fault " << fault);
    const auto result = f.Load(archive);
    CHECK_FALSE(result);
    CHECK(result.error == (fault == 19 ? Error::kInvalidZipChecksum : Error::kInvalidZip));
  }
  for (size_t length : {size_t(0), size_t(21), original.central - 1, original.bytes.size() - 1}) {
    auto archive = original;
    archive.bytes.resize(length);
    CHECK_FALSE(f.Load(archive));
  }
}

REX_TEST_CASE("SPIR-V pack proves extent partition before any payload checksum scan",
              "[gpu][spirv-pack]") {
  Fixture f;
  const auto nested = Zip({{"profile.json", Text(f.profile)}});
  auto members = f.Members();
  members[0].second = Bytes(32, ' ');
  members[0].second.insert(members[0].second.end(), nested.bytes.begin(),
                           nested.bytes.begin() + nested.central);
  auto control = Zip(members);
  // Matching local/central headers deliberately contain the wrong checksum.
  // With a valid extent partition, this reaches the checksum-specific error.
  const u32 wrong_crc = Crc(members[0].second) ^ 1;
  Set32(control.bytes, control.local_rows[0] + 14, wrong_crc);
  Set32(control.bytes, control.central_rows[0] + 16, wrong_crc);
  REQUIRE(f.Load(control).error == Error::kInvalidZipChecksum);
  auto overlapping = control;
  const size_t nested_local = overlapping.local_rows[0] + 30 + members[0].first.size() + 32;
  // Point profile's central entry at a fully valid matching local header inside
  // manifest's body. Reject overlap before encountering that first wrong CRC.
  Set32(overlapping.bytes, overlapping.central_rows[1] + 42, u32(nested_local));
  CHECK(f.Load(overlapping).error == Error::kInvalidZip);
  CHECK(overlapping.bytes.size() < 4096);  // Small deterministic work-order proof.
}

REX_TEST_CASE("SPIR-V pack rejects duplicate unknown unused and missing members",
              "[gpu][spirv-pack]") {
  Fixture f;
  auto members = f.Members();
  members.push_back(members.back());
  CHECK(f.Load(Zip(members)).error == Error::kInvalidZip);
  members = f.Members();
  members.emplace_back("../escape", Text("x"));
  CHECK(f.Load(Zip(members)).error == Error::kInvalidZip);
  members = f.Members();
  members.emplace_back("spirv/" + std::string(64, 'f') + ".spv", Module());
  CHECK(f.Load(Zip(members)).error == Error::kManifestMismatch);
  members = f.Members();
  members.erase(members.begin() + 1);
  CHECK_FALSE(f.Load(Zip(members)));
}

REX_TEST_CASE("SPIR-V pack rejects schema identity numeric and metadata faults",
              "[gpu][spirv-pack]") {
  for (unsigned fault = 0; fault < 28; ++fault) {
    Fixture f;
    auto& row = f.manifest["variants"][0];
    switch (fault) {
      case 0:
        f.manifest["schema"] = "thp8.shader-pack/v1";
        break;
      case 1:
        f.manifest["extra"] = true;
        break;
      case 2:
        f.manifest["profile_size"] = true;
        break;
      case 3:
        f.manifest["profile_sha256"] = std::string(64, 'f');
        break;
      case 4:
        f.manifest["translator"]["profile_canonical"] = "other";
        break;
      case 5:
        f.manifest["translator"]["sdk_identity"] = "other";
        break;
      case 6:
        f.manifest["validation_flags"] = Json::array();
        break;
      case 7:
        f.manifest["variants"] = Json::array();
        break;
      case 8:
        f.manifest["variants"].push_back(row);
        break;
      case 9:
        row["stage"] = "compute";
        break;
      case 10:
        row["modification"] = "0000000100000000";
        break;
      case 11:
        row["modification"] = "000000000000000A";
        break;
      case 12:
        row["endian"] = "big";
        break;
      case 13:
        row["sha256"] = std::string(64, 'A');
        break;
      case 14:
        row["size"] = -1;
        break;
      case 15:
        row["used_texture_mask"] = true;
        break;
      case 16:
        row["used_texture_mask"] = 1;
        break;
      case 17:
        row["texture_bindings"] =
            Json::array({{{"fetch_constant", 32}, {"dimension", 0}, {"is_signed", 0}}});
        break;
      case 18:
        row["sampler_bindings"] = Json::array({{{"fetch_constant", 0},
                                                {"mag_filter", 1},
                                                {"min_filter", 1},
                                                {"mip_filter", 1},
                                                {"aniso_filter", 1}}});
        break;
      case 19:
        row["texture_bindings"] = "bad";
        break;
      case 20:
        row["size"] = 4;
        break;
      case 21:
        row["member"] = "spirv/" + std::string(64, 'f') + ".spv";
        break;
      case 22:
        row["extra"] = 0;
        break;
      case 23:
        row["profile_sha256"] = std::string(64, 'f');
        break;
      case 24:
        row["sdk_identity"] = "other";
        break;
      case 25:
        f.manifest["translator_sha256"] = "bad";
        break;
      case 26:
        f.manifest["translator"]["target_env"] = "vulkan1.2";
        break;
      case 27:
        f.manifest["translator"]["required_features"] = Json::array();
        break;
    }
    INFO("fault " << fault);
    CHECK_FALSE(f.Load(f.Build()));
  }
}

REX_TEST_CASE("SPIR-V pack rejects duplicate JSON fields and deep JSON before activation",
              "[gpu][spirv-pack]") {
  Fixture f;
  auto members = f.Members();
  members[0].second = Text("{\"schema\":1,\"schema\":2}");
  CHECK(f.Load(Zip(members)).error == Error::kInvalidJson);
  members[0].second = Text("{\"root\":" + std::string(65, '[') + "0" + std::string(65, ']') + "}");
  CHECK(f.Load(Zip(members)).error == Error::kResourceLimit);
  members[0].second = Text("{\"root\":NaN}");
  CHECK(f.Load(Zip(members)).error == Error::kInvalidJson);
}

REX_TEST_CASE("SPIR-V pack deduplicates payload aliases but preserves every full modification",
              "[gpu][spirv-pack]") {
  Fixture f;
  auto second = f.manifest["variants"][0];
  second["modification"] = "0000000000000001";
  f.manifest["variants"].push_back(second);
  auto loaded = f.Load(f.Build());
  REQUIRE(loaded);
  CHECK(loaded.pack->variant_count() == 2);
  auto* first = loaded.pack->Find(kSource, xenos::ShaderType::kVertex, 0);
  auto* other = loaded.pack->Find(kSource, xenos::ShaderType::kVertex, 1);
  REQUIRE(first);
  REQUIRE(other);
  CHECK(first != other);
  CHECK(first->payload == other->payload);
  CHECK(loaded.pack->owned_payload_bytes() == f.module.size());
  f.manifest["variants"][1]["texture_bindings"] =
      Json::array({{{"fetch_constant", 0}, {"dimension", 0}, {"is_signed", 0}}});
  f.manifest["variants"][1]["used_texture_mask"] = 1;
  CHECK(f.Load(f.Build()).error == Error::kInvalidVariant);
}

REX_TEST_CASE("SPIR-V pack validates every module framing and matching stage",
              "[gpu][spirv-pack]") {
  for (unsigned fault = 0; fault < 5; ++fault) {
    Fixture f;
    if (fault == 0)
      Set32(f.module, 0, 0);
    if (fault == 1)
      Set32(f.module, 4, 0x10000);
    if (fault == 2)
      Set32(f.module, 11 * 4, 4);
    if (fault == 3)
      Add32(f.module, (1u << 16) | 50);
    if (fault == 4)
      f.module.resize(20);
    auto& row = f.manifest["variants"][0];
    row["output_sha256"] = Hash(f.module);
    row["member"] = "spirv/" + Hash(f.module) + ".spv";
    row["size"] = f.module.size();
    CHECK(f.Load(f.Build()).error == Error::kInvalidImport);
  }
}

REX_TEST_CASE("SPIR-V pack rejects payload changes even with a newly pinned whole archive",
              "[gpu][spirv-pack]") {
  Fixture f;
  auto members = f.Members();
  members[2].second[8] ^= 1;  // CRC recomputed by Zip; manifest module hash remains stale.
  CHECK(f.Load(Zip(members)).error == Error::kMemberHashMismatch);
}

REX_TEST_CASE("SPIR-V pack rejects member resource bounds before allocating payloads",
              "[gpu][spirv-pack]") {
  Fixture f;
  const auto original = f.Build();
  const u32 limits[] = {u32(StrictSpirvPack::kMaximumManifestBytes),
                        u32(StrictSpirvPack::kMaximumProfileBytes),
                        u32(SPIRVShader::kMaxImportBinaryBytes)};
  for (size_t i = 0; i < 3; ++i) {
    auto archive = original;
    Set32(archive.bytes, archive.central_rows[i] + 20, limits[i] + 1);
    Set32(archive.bytes, archive.central_rows[i] + 24, limits[i] + 1);
    CHECK(f.Load(archive).error == Error::kResourceLimit);
  }
  auto row = f.manifest["variants"][0];
  f.manifest["variants"] = Json::array();
  for (size_t i = 0; i <= StrictSpirvPack::kMaximumVariants; ++i)
    f.manifest["variants"].push_back(row);
  CHECK(f.Load(f.Build()).error == Error::kResourceLimit);
}

REX_TEST_CASE("SPIR-V pack retains full ordered binding values and rejects shared-validator faults",
              "[gpu][spirv-pack]") {
  Fixture f;
  auto& row = f.manifest["variants"][0];
  row["texture_bindings"] =
      Json::array({{{"fetch_constant", 31}, {"dimension", 3}, {"is_signed", 1}},
                   {{"fetch_constant", 2}, {"dimension", 1}, {"is_signed", 0}}});
  row["sampler_bindings"] = Json::array({{{"fetch_constant", 31},
                                          {"mag_filter", 3},
                                          {"min_filter", 0},
                                          {"mip_filter", 2},
                                          {"aniso_filter", 7}}});
  row["used_texture_mask"] = (1u << 31) | (1u << 2);
  auto valid = f.Load(f.Build());
  REQUIRE(valid);
  const auto& payload = *valid.pack->Find(kSource, xenos::ShaderType::kVertex, 0)->payload;
  REQUIRE(payload.texture_bindings.size() == 2);
  CHECK(payload.texture_bindings[0].fetch_constant == 31);
  CHECK(payload.texture_bindings[1].fetch_constant == 2);
  CHECK(payload.sampler_bindings[0].aniso_filter == 7);
  const auto correct = row;
  for (unsigned fault = 0; fault < 9; ++fault) {
    row = correct;
    switch (fault) {
      case 0:
        row["texture_bindings"][0]["is_signed"] = true;
        break;
      case 1:
        row["texture_bindings"][0]["dimension"] = 4;
        break;
      case 2:
        row["texture_bindings"][0]["fetch_constant"] = -1;
        break;
      case 3:
        row["texture_bindings"].push_back(row["texture_bindings"][0]);
        break;
      case 4:
        row["sampler_bindings"][0]["mag_filter"] = 2;
        break;
      case 5:
        row["sampler_bindings"][0]["min_filter"] = 2;
        break;
      case 6:
        row["sampler_bindings"][0]["aniso_filter"] = 6;
        break;
      case 7:
        row["sampler_bindings"][0]["fetch_constant"] = 3;
        break;
      case 8:
        row["sampler_bindings"].push_back(row["sampler_bindings"][0]);
        break;
    }
    INFO("fault " << fault);
    CHECK_FALSE(f.Load(f.Build()));
  }
}

REX_TEST_CASE("SPIR-V pack supports ordinary pixel module with exact full modification",
              "[gpu][spirv-pack]") {
  Fixture f;
  f.module = Module(true);
  auto& row = f.manifest["variants"][0];
  row["stage"] = "pixel";
  row["modification"] = "0000000100000000";
  row["output_sha256"] = Hash(f.module);
  row["member"] = "spirv/" + Hash(f.module) + ".spv";
  row["size"] = f.module.size();
  auto loaded = f.Load(f.Build());
  REQUIRE(loaded);
  CHECK(loaded.pack->Find(kSource, xenos::ShaderType::kPixel, u64(1) << 32) != nullptr);
  CHECK(loaded.pack->Find(kSource, xenos::ShaderType::kPixel, 0) == nullptr);
}

#if defined(__unix__) || defined(__APPLE__)
REX_TEST_CASE("SPIR-V pack loader refuses nonregular files without blocking", "[gpu][spirv-pack]") {
  CHECK(LoadStrictSpirvPack("/dev/null", std::string(64, 'a'), kSdk, Profile()).error ==
        Error::kReadFailed);
}
#endif
