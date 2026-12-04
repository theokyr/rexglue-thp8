/**
 * @file        tests/unit/gpu/strict_spirv_gate_test.cpp
 * @brief       Strict SPIR-V helpers (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "rex_test.h"
#include <array>
#include <stdexcept>
#include "gpu/xenos/pipeline/shader/strict_spirv_gate.h"
#include "gpu/xenos/pipeline/shader/spirv.h"

namespace {
using namespace rex::gpu;
using rex::u16;
using rex::u32;
using rex::u64;
using rex::u8;
namespace xenos = rex::xenos;
using Stage = xenos::ShaderType;
}  // namespace

REX_TEST_CASE("Strict shader scope admits ordinary vertex and fragment",
              "[gpu][strict-spirv-gate]") {
  CHECK(StrictSpirvOrdinaryScope(Stage::kVertex, 0xFFFFFFFFu, false, false));
  CHECK(StrictSpirvOrdinaryScope(Stage::kPixel, UINT64_MAX, false, false));
  CHECK_FALSE(StrictSpirvOrdinaryScope(Stage(7), 0, false, false));
}

REX_TEST_CASE("Strict shader scope rejects actual unsupported use", "[gpu][strict-spirv-gate]") {
  CHECK_FALSE(StrictSpirvOrdinaryScope(Stage::kVertex, u64(1) << 32, false, false));
  CHECK_FALSE(StrictSpirvOrdinaryScope(Stage::kVertex, u64(1) << 63, false, false));
  for (Stage stage : {Stage::kVertex, Stage::kPixel}) {
    CHECK_FALSE(StrictSpirvOrdinaryScope(stage, 0, true, false));
    CHECK_FALSE(StrictSpirvOrdinaryScope(stage, 0, false, true));
  }
}

REX_TEST_CASE("Strict XXH hit requires exact stage size and normalized words",
              "[gpu][strict-spirv-gate]") {
  std::array<u32, 2> owned{0x01234567, 0x89ABCDEF};
  std::array<u32, 2> guest = std::endian::native == std::endian::little
                                 ? std::array<u32, 2>{0x67452301, 0xEFCDAB89}
                                 : owned;
  CHECK(StrictSpirvShaderIdentity(Stage::kVertex, owned, Stage::kVertex, guest));
  CHECK_FALSE(StrictSpirvShaderIdentity(Stage::kVertex, owned, Stage::kPixel, guest));
  CHECK_FALSE(StrictSpirvShaderIdentity(Stage::kVertex, owned, Stage::kVertex,
                                        std::span<const u32>(guest).first(1)));
  guest[1] ^= 1;
  CHECK_FALSE(StrictSpirvShaderIdentity(Stage::kVertex, owned, Stage::kVertex, guest));
}

REX_TEST_CASE("Strict source identity is explicit little endian", "[gpu][strict-spirv-gate]") {
  std::array<u32, 2> words{0x01234567, 0x89ABCDEF};
  const std::string bytes("\x67\x45\x23\x01\xEF\xCD\xAB\x89", 8);
  CHECK(StrictSpirvSourceSha256(words) == rex::crypto::sha256(bytes));
  CHECK(StrictSpirvSourceSha256({}) ==
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
}

REX_TEST_CASE("Strict proof counters distinguish operation units", "[gpu][strict-spirv-gate]") {
  StrictSpirvProofCounters counters;
  counters.Increment(counters.imports);
  counters.Increment(counters.guest_modules);
  counters.Increment(counters.real_pipelines);
  counters.Increment(counters.real_pipelines);
  CHECK(counters.imports.load() == 1);
  CHECK(counters.guest_modules.load() == 1);
  CHECK(counters.real_pipelines.load() == 2);
  CHECK(counters.native_translations.load() == 0);
  counters.Increment(counters.native_translations);
  CHECK(counters.native_translations.load() == 1);
  CHECK_FALSE(counters.saturated.load());
}

REX_TEST_CASE("Strict proof counters saturate only on lost increment", "[gpu][strict-spirv-gate]") {
  StrictSpirvProofCounters counters;
  counters.imports.store(UINT64_MAX - 1);
  counters.Increment(counters.imports);
  CHECK(counters.imports.load() == UINT64_MAX);
  CHECK_FALSE(counters.saturated.load());
  counters.Increment(counters.imports);
  CHECK(counters.imports.load() == UINT64_MAX);
  CHECK(counters.saturated.load());
}

REX_TEST_CASE("Strict published import provenance cannot be inferred from validation",
              "[gpu][strict-spirv-gate]") {
  u32 ucode = 0;
  SPIRVShader shader(Stage::kVertex, 1, &ucode, 1, std::endian::native);
  auto& translation =
      static_cast<SPIRVShader::SPIRVTranslation&>(*shader.GetOrCreateTranslation(0));
  SPIRVShader::OwnedSpirvImport input;
  // Authored framing fixture. Not a replacement for qualified cooker spirv-val.
  for (u32 word : {0x07230203u,
                   0x00010000u,
                   0u,
                   5u,
                   0u,
                   (2u << 16) | 17u,
                   1u,
                   (3u << 16) | 14u,
                   0u,
                   1u,
                   (5u << 16) | 15u,
                   0u,
                   3u,
                   0x6E69616Du,
                   0u,
                   (2u << 16) | 19u,
                   1u,
                   (3u << 16) | 33u,
                   2u,
                   1u,
                   (5u << 16) | 54u,
                   1u,
                   3u,
                   0u,
                   2u,
                   (2u << 16) | 248u,
                   4u,
                   (1u << 16) | 253u,
                   (1u << 16) | 56u}) {
    for (unsigned shift = 0; shift < 32; shift += 8)
      input.binary.push_back(u8(word >> shift));
  }
  CHECK_FALSE(translation.IsOwnedImport());
  REQUIRE(SPIRVShader::ValidateOwnedImport(input, Stage::kVertex, 0) ==
          SPIRVShader::ImportResult::kValid);
  CHECK_FALSE(translation.IsOwnedImport());
  CHECK_FALSE(translation.IsTranslated());
  REQUIRE(translation.ImportOwned(input) == SPIRVShader::ImportResult::kImported);
  CHECK(translation.IsOwnedImport());
  REQUIRE(translation.ImportOwned(input) == SPIRVShader::ImportResult::kAlreadyImported);
  CHECK(translation.IsOwnedImport());
}

REX_TEST_CASE("Strict shader guard latches unsuccessful exits", "[gpu][strict-spirv-gate]") {
  GuestGpuLifecycle lifecycle(true);
  { StrictSpirvFailureGuard guard(&lifecycle, {GuestGpuFatalReason::kVariantMissing, 7, 8, 9, 1}); }
  GuestGpuFatalRecord record;
  REQUIRE(lifecycle.CopyFatal(record));
  CHECK(record.reason == GuestGpuFatalReason::kVariantMissing);
  CHECK(record.detail == 7);
  CHECK(record.shader_hash == 8);
  CHECK(record.modification == 9);
  CHECK(record.stage == 1);
}

REX_TEST_CASE("Strict shader success disarms failure and false does not",
              "[gpu][strict-spirv-gate]") {
  GuestGpuLifecycle lifecycle(true);
  {
    StrictSpirvFailureGuard guard(&lifecycle, {GuestGpuFatalReason::kImportRejected});
    CHECK(guard.Finish());
  }
  CHECK_FALSE(lifecycle.HasFatal());
  {
    StrictSpirvFailureGuard guard(&lifecycle, {GuestGpuFatalReason::kImportRejected});
    CHECK_FALSE(guard.Finish(false));
  }
  CHECK(lifecycle.HasFatal());
}

REX_TEST_CASE("Strict shader exceptions latch without replacing first reason",
              "[gpu][strict-spirv-gate]") {
  GuestGpuLifecycle lifecycle(true);
  try {
    StrictSpirvFailureGuard guard(&lifecycle, {GuestGpuFatalReason::kPipelineCreationFailed});
    lifecycle.ReportFatal({GuestGpuFatalReason::kShaderModuleFailed, 3});
    throw std::runtime_error("synthetic failure");
  } catch (const std::runtime_error&) {}
  GuestGpuFatalRecord record;
  REQUIRE(lifecycle.CopyFatal(record));
  CHECK(record.reason == GuestGpuFatalReason::kShaderModuleFailed);
  CHECK(record.detail == 3);
}

REX_TEST_CASE("Disabled strict shader guard preserves legacy behavior",
              "[gpu][strict-spirv-gate]") {
  GuestGpuLifecycle lifecycle(false);
  { StrictSpirvFailureGuard guard(&lifecycle, {GuestGpuFatalReason::kPackActivation}); }
  { StrictSpirvFailureGuard guard(nullptr, {GuestGpuFatalReason::kPackActivation}); }
  CHECK_FALSE(lifecycle.HasFatal());
}
