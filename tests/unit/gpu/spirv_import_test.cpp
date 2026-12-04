/**
 * @file        tests/unit/gpu/spirv_import_test.cpp
 * @brief       Checked owned SPIR-V import (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "rex_test.h"

#include <array>
#include <atomic>
#include <cstring>
#include <thread>

#include "gpu/xenos/pipeline/shader/spirv.h"

namespace {
using rex::u32;
using rex::u64;
using rex::u8;
using rex::gpu::SPIRVShader;
using rex::xenos::ShaderType;
using Result = SPIRVShader::ImportResult;
using Input = SPIRVShader::OwnedSpirvImport;

void Append(std::vector<u8>& bytes, std::initializer_list<u32> words) {
  for (u32 word : words) {
    for (unsigned shift = 0; shift < 32; shift += 8)
      bytes.push_back(u8(word >> shift));
  }
}
void SetWord(Input& input, size_t index, u32 word) {
  for (unsigned i = 0; i < 4; ++i)
    input.binary[index * 4 + i] = u8(word >> (i * 8));
}

// Authored tiny modules, not guest-derived fixtures. Import checks framing only;
// these tests do not replace spirv-val or module/profile reflection validation.
Input Module(bool fragment = false) {
  Input input;
  Append(input.binary, {0x07230203, 0x00010000, 0, 5, 0, (2u << 16) | 17, 1, (3u << 16) | 14, 0, 1,
                        (5u << 16) | 15, fragment ? 4u : 0u, 3, 0x6E69616D, 0});
  if (fragment)
    Append(input.binary, {(3u << 16) | 16, 3, 7});
  Append(input.binary, {(2u << 16) | 19, 1, (3u << 16) | 33, 2, 1, (5u << 16) | 54, 1, 3, 0, 2,
                        (2u << 16) | 248, 4, (1u << 16) | 253, (1u << 16) | 56});
  return input;
}
Input BoundModule() {
  auto input = Module();
  input.texture_bindings = {{2, 1, 0}, {31, 3, 1}};
  input.sampler_bindings = {{2, 0, 1, 2, 7}, {31, 3, 3, 3, 5}};
  input.used_texture_mask = (1u << 2) | (1u << 31);
  return input;
}
struct Fixture {
  u32 ucode = 0;
  SPIRVShader shader;
  explicit Fixture(ShaderType type = ShaderType::kVertex)
      : shader(type, 1, &ucode, 1, std::endian::native) {}
  SPIRVShader::SPIRVTranslation& Translation(u64 modification = 0) {
    return static_cast<SPIRVShader::SPIRVTranslation&>(
        *shader.GetOrCreateTranslation(modification));
  }
};
void CheckUnpublished(Fixture& fixture) {
  CHECK_FALSE(fixture.Translation().IsValid());
  CHECK_FALSE(fixture.Translation().IsTranslated());
  CHECK(fixture.Translation().GetTranslatedBinary().empty());
  CHECK_FALSE(fixture.shader.AreBindingsReady());
  CHECK(fixture.shader.GetTextureBindingsAfterTranslation().empty());
  CHECK(fixture.shader.GetSamplerBindingsAfterTranslation().empty());
  CHECK(fixture.shader.GetUsedTextureMaskAfterTranslation() == 0);
}
}  // namespace

REX_TEST_CASE("SPIR-V owned import publishes immutable bytes and ordered bindings",
              "[gpu][spirv-import]") {
  Fixture f;
  const auto& before = f.shader.GetTextureBindingsAfterTranslation();
  auto input = BoundModule();
  auto expected = input.binary;
  REQUIRE(f.Translation().ImportOwned(input) == Result::kImported);
  input.binary.clear();
  input.texture_bindings.clear();
  REQUIRE(f.Translation().IsValid());
  REQUIRE(f.Translation().IsTranslated());
  CHECK(f.Translation().GetTranslatedBinary() == expected);
  CHECK(before.empty());  // Pre-publication references remain safe, not live views.
  REQUIRE(f.shader.AreBindingsReady());
  const auto& textures = f.shader.GetTextureBindingsAfterTranslation();
  const auto& samplers = f.shader.GetSamplerBindingsAfterTranslation();
  REQUIRE(textures.size() == 2);
  REQUIRE(samplers.size() == 2);
  CHECK(u32(textures[0].fetch_constant) == 2);
  CHECK(u32(textures[1].fetch_constant) == 31);
  CHECK(u32(textures[1].dimension) == 3);
  CHECK(u32(textures[1].is_signed) == 1);
  CHECK(u32(samplers[0].mag_filter) == 0);
  CHECK(u32(samplers[0].min_filter) == 1);
  CHECK(u32(samplers[0].mip_filter) == 2);
  CHECK(u32(samplers[0].aniso_filter) == 7);
  CHECK(f.shader.GetUsedTextureMaskAfterTranslation() == ((1u << 2) | (1u << 31)));
  CHECK(f.Translation().ImportOwned(BoundModule()) == Result::kAlreadyImported);
  CHECK(f.Translation(1).ImportOwned(BoundModule()) == Result::kImported);
  CHECK(&textures == &f.shader.GetTextureBindingsAfterTranslation());
}

REX_TEST_CASE("SPIR-V import accepts matching ordinary vertex and fragment stages",
              "[gpu][spirv-import]") {
  for (bool fragment : {false, true}) {
    Fixture f(fragment ? ShaderType::kPixel : ShaderType::kVertex);
    CHECK(f.Translation().ImportOwned(Module(fragment)) == Result::kImported);
  }
  Fixture wrong;
  CHECK(wrong.Translation().ImportOwned(Module(true)) == Result::kInvalidBinary);
  CheckUnpublished(wrong);
  Fixture host_stage;
  CHECK(host_stage.Translation(u64(1) << 32).ImportOwned(Module()) == Result::kUnsupportedStage);
  Fixture unknown(ShaderType(2));
  CHECK(unknown.Translation().ImportOwned(Module()) == Result::kUnsupportedStage);
}

REX_TEST_CASE("SPIR-V import rejects truncated and oversized modules without publication",
              "[gpu][spirv-import]") {
  const auto complete = Module();
  for (size_t size = 0; size < complete.binary.size(); ++size) {
    Fixture f;
    auto input = complete;
    input.binary.resize(size);
    CHECK(f.Translation().ImportOwned(std::move(input)) == Result::kInvalidBinary);
    CheckUnpublished(f);
  }
  Fixture f;
  auto input = complete;
  input.binary.resize(SPIRVShader::kMaxImportBinaryBytes + 4);
  CHECK(f.Translation().ImportOwned(std::move(input)) == Result::kInvalidBinary);
  CheckUnpublished(f);
}

REX_TEST_CASE("SPIR-V import validates basic header and instruction framing",
              "[gpu][spirv-import]") {
  const std::pair<size_t, u32> mutations[] = {{0, 0x03022307},
                                              {1, 0},
                                              {1, 0x00010700},
                                              {1, 0x01010000},
                                              {1, 0x00010001},
                                              {3, 0},
                                              {3, 0x00400000},
                                              {4, 1},
                                              {5, 17},
                                              {5, (65535u << 16) | 17},
                                              {5, (1u << 16) | 17},
                                              {7, (2u << 16) | 14},
                                              {8, 1},
                                              {9, 3},
                                              {10, (4u << 16) | 15},
                                              {11, 5},
                                              {12, 0},
                                              {12, 5},
                                              {13, 0x006E6961},
                                              {14, 0x01000000},
                                              {20, (4u << 16) | 54},
                                              {22, 4},
                                              {22, 5},
                                              {28, (2u << 16) | 56}};
  for (auto [index, value] : mutations) {
    INFO("word " << index << " value " << value);
    Fixture f;
    auto input = Module();
    SetWord(input, index, value);
    CHECK(f.Translation().ImportOwned(std::move(input)) == Result::kInvalidBinary);
    CheckUnpublished(f);
  }
  for (u32 minor = 0; minor <= 6; ++minor) {
    Fixture f;
    auto input = Module();
    SetWord(input, 1, 0x00010000 | (minor << 8));
    CHECK(f.Translation().ImportOwned(std::move(input)) == Result::kImported);
  }
}

REX_TEST_CASE("SPIR-V import rejects duplicate entry points and specialization",
              "[gpu][spirv-import]") {
  const std::vector<std::vector<u32>> suffixes = {{(5u << 16) | 15, 0, 3, 0x6E69616D, 0},
                                                  {(3u << 16) | 14, 0, 1},
                                                  {(4u << 16) | 71, 3, 1, 0},
                                                  {(5u << 16) | 72, 3, 0, 1, 0},
                                                  {(1u << 16) | 56},
                                                  {(5u << 16) | 54, 1, 3, 0, 2}};
  for (const auto& suffix : suffixes) {
    Fixture f;
    auto input = Module();
    for (auto word : suffix)
      Append(input.binary, {word});
    CHECK(f.Translation().ImportOwned(std::move(input)) == Result::kInvalidBinary);
    CheckUnpublished(f);
  }
  for (u32 opcode = 48; opcode <= 52; ++opcode) {
    Fixture f;
    auto input = Module();
    Append(input.binary, {(1u << 16) | opcode});
    CHECK(f.Translation().ImportOwned(std::move(input)) == Result::kInvalidBinary);
  }
}

REX_TEST_CASE("SPIR-V import checks entry interface bounds and required declarations",
              "[gpu][spirv-import]") {
  for (u32 id : {0u, 4u, 5u}) {
    Fixture f;
    auto input = Module();
    input.binary.insert(input.binary.begin() + 15 * 4, 4, 0);
    SetWord(input, 10, (6u << 16) | 15);
    SetWord(input, 15, id);
    CHECK(f.Translation().ImportOwned(std::move(input)) ==
          (id == 4 ? Result::kImported : Result::kInvalidBinary));
  }
  for (auto [start, count] : {std::pair<size_t, size_t>{5, 2}, {7, 3}, {10, 5}}) {
    Fixture f;
    auto input = Module();
    input.binary.erase(input.binary.begin() + start * 4,
                       input.binary.begin() + (start + count) * 4);
    CHECK(f.Translation().ImportOwned(std::move(input)) == Result::kInvalidBinary);
  }
}

REX_TEST_CASE("SPIR-V import validates untruncated texture metadata and exact mask",
              "[gpu][spirv-import]") {
  for (unsigned fault = 0; fault < 6; ++fault) {
    Fixture f;
    auto input = BoundModule();
    switch (fault) {
      case 0:
        input.texture_bindings[0].fetch_constant = 32;
        break;
      case 1:
        input.texture_bindings[0].dimension = 4;
        break;
      case 2:
        input.texture_bindings[0].is_signed = 2;
        break;
      case 3:
        input.used_texture_mask ^= 1;
        break;
      case 4:
        input.texture_bindings.push_back(input.texture_bindings[0]);
        break;
      case 5:
        input.texture_bindings.resize(SPIRVShader::kMaxImportTextureBindings + 1);
        break;
    }
    CHECK(f.Translation().ImportOwned(std::move(input)) == Result::kInvalidMetadata);
    CheckUnpublished(f);
  }
  Fixture f;
  auto input = Module();
  for (u32 fetch = 0; fetch < 32; ++fetch) {
    for (u32 dim = 0; dim < 4; ++dim) {
      for (u32 sign = 0; sign < 2; ++sign)
        input.texture_bindings.push_back({fetch, dim, sign});
    }
  }
  input.used_texture_mask = UINT32_MAX;
  CHECK(f.Translation().ImportOwned(std::move(input)) == Result::kImported);
  CHECK(f.shader.GetTextureBindingsAfterTranslation().size() == 256);
}

REX_TEST_CASE("SPIR-V import validates sampler enums count uniqueness and membership",
              "[gpu][spirv-import]") {
  for (unsigned fault = 0; fault < 12; ++fault) {
    Fixture f;
    auto input = BoundModule();
    auto& s = input.sampler_bindings[0];
    switch (fault) {
      case 0:
        s.fetch_constant = 32;
        break;
      case 1:
        s.fetch_constant = 3;
        break;
      case 2:
        s.mag_filter = 2;
        break;
      case 3:
        s.mag_filter = 4;
        break;
      case 4:
        s.min_filter = 2;
        break;
      case 5:
        s.min_filter = 4;
        break;
      case 6:
        s.mip_filter = 4;
        break;
      case 7:
        s.aniso_filter = 6;
        break;
      case 8:
        s.aniso_filter = 8;
        break;
      case 9:
        input.sampler_bindings.push_back(s);
        break;
      case 10:
        input.sampler_bindings.resize(SPIRVShader::kMaxImportSamplerBindings + 1);
        break;
      case 11:
        input.texture_bindings.clear();
        input.used_texture_mask = 0;
        break;
    }
    CHECK(f.Translation().ImportOwned(std::move(input)) == Result::kInvalidMetadata);
    CheckUnpublished(f);
  }
}

REX_TEST_CASE("SPIR-V import never replaces a published variant or shader binding order",
              "[gpu][spirv-import]") {
  Fixture f;
  REQUIRE(f.Translation().ImportOwned(BoundModule()) == Result::kImported);
  const auto expected = f.Translation().GetTranslatedBinary();
  auto changed = BoundModule();
  SetWord(changed, 2, 1);  // Valid framing, different generator metadata / bytes.
  CHECK(f.Translation().ImportOwned(changed) == Result::kTranslationConflict);
  CHECK(f.Translation(1).ImportOwned(changed) == Result::kImported);
  for (unsigned fault = 0; fault < 4; ++fault) {
    auto input = BoundModule();
    if (fault == 0)
      std::swap(input.texture_bindings[0], input.texture_bindings[1]);
    if (fault == 1)
      std::swap(input.sampler_bindings[0], input.sampler_bindings[1]);
    if (fault == 2)
      input.texture_bindings[0].is_signed = 1;
    if (fault == 3)
      input.sampler_bindings[0].mag_filter = 1;
    CHECK(f.Translation().ImportOwned(input) == Result::kBindingsConflict);
    CHECK(f.Translation(2 + fault).ImportOwned(input) == Result::kBindingsConflict);
    CHECK_FALSE(f.Translation(2 + fault).IsTranslated());
  }
  CHECK(f.Translation().GetTranslatedBinary() == expected);
  CHECK(f.Translation().IsValid());
  CHECK(f.Translation(2).ImportOwned(BoundModule()) == Result::kImported);
}

REX_TEST_CASE("SPIR-V import does not revive invalidated or native-published translations",
              "[gpu][spirv-import]") {
  struct TestTranslation : SPIRVShader::SPIRVTranslation {
    using SPIRVTranslation::SPIRVTranslation;
    using Translation::Invalidate;
    using Translation::PublishOwnedBinary;
  };
  Fixture f;
  TestTranslation imported(f.shader, 0);
  REQUIRE(imported.ImportOwned(Module()) == Result::kImported);
  imported.Invalidate();
  CHECK(imported.ImportOwned(Module()) == Result::kTranslationConflict);
  CHECK_FALSE(imported.IsValid());
  CHECK(imported.IsTranslated());
  TestTranslation native(f.shader, 1);
  native.PublishOwnedBinary(Module().binary);  // Simulates a non-import publication.
  CHECK(native.ImportOwned(Module()) == Result::kTranslationConflict);
}

REX_TEST_CASE("SPIR-V concurrent imports publish one immutable result to readers",
              "[gpu][spirv-import]") {
  Fixture f;
  auto& translation = f.Translation();  // Map access is deliberately serialized.
  const auto expected = BoundModule().binary;
  std::atomic<bool> start{false}, failed{false};
  std::atomic<unsigned> imported{0}, reused{0};
  std::array<std::thread, 8> writers;
  for (auto& writer : writers) {
    writer = std::thread([&] {
      while (!start.load(std::memory_order_acquire))
        std::this_thread::yield();
      for (unsigned i = 0; i < 16; ++i) {
        auto result = translation.ImportOwned(BoundModule());
        if (result == Result::kImported)
          ++imported;
        else if (result == Result::kAlreadyImported)
          ++reused;
        else
          failed = true;
      }
    });
  }
  std::thread reader([&] {
    while (!start.load(std::memory_order_acquire))
      std::this_thread::yield();
    // Do not let a fast reader finish before the first publication and make
    // every visibility assertion vacuous. Failure allows a broken writer out.
    while (!translation.IsTranslated() && !failed.load())
      std::this_thread::yield();
    for (unsigned i = 0; i < 4096; ++i) {
      if (!translation.IsTranslated() || !translation.IsValid() ||
          translation.GetTranslatedBinary() != expected || !f.shader.AreBindingsReady() ||
          f.shader.GetTextureBindingsAfterTranslation().size() != 2 ||
          f.shader.GetSamplerBindingsAfterTranslation().size() != 2 ||
          f.shader.GetUsedTextureMaskAfterTranslation() != ((1u << 2) | (1u << 31)))
        failed = true;
    }
  });
  start.store(true, std::memory_order_release);
  for (auto& writer : writers)
    writer.join();
  reader.join();
  CHECK_FALSE(failed.load());
  CHECK(imported.load() == 1);
  CHECK(reused.load() == 127);
}

REX_TEST_CASE("SPIR-V concurrent variants reject conflicting binding publications",
              "[gpu][spirv-import]") {
  Fixture f;
  auto& a = f.Translation();
  auto& b = f.Translation(1);
  std::atomic<bool> start{false};
  Result result_a{}, result_b{};
  std::thread first([&] {
    while (!start.load(std::memory_order_acquire))
      std::this_thread::yield();
    result_a = a.ImportOwned(BoundModule());
  });
  std::thread second([&] {
    while (!start.load(std::memory_order_acquire))
      std::this_thread::yield();
    auto input = BoundModule();
    std::swap(input.texture_bindings[0], input.texture_bindings[1]);
    result_b = b.ImportOwned(std::move(input));
  });
  start.store(true, std::memory_order_release);
  first.join();
  second.join();
  CHECK(((result_a == Result::kImported && result_b == Result::kBindingsConflict) ||
         (result_b == Result::kImported && result_a == Result::kBindingsConflict)));
  CHECK(a.IsValid() != b.IsValid());
  CHECK(f.shader.GetTextureBindingsAfterTranslation().size() == 2);
}
