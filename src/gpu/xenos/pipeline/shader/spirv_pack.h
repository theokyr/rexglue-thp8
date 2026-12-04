/**
 * @file        gpu/xenos/pipeline/shader/spirv_pack.h
 * @brief       Strict prelaunch SPIR-V pack loader (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <tuple>

#include "gpu/xenos/pipeline/shader/spirv.h"

namespace rex::gpu {

enum class StrictSpirvPackError {
  kNone,
  kInvalidArguments,
  kReadFailed,
  kResourceLimit,
  kArchiveHashMismatch,
  kInvalidZip,
  kInvalidJson,
  kManifestMismatch,
  kProfileMismatch,
  kSdkIdentityMismatch,
  kMemberHashMismatch,
  kInvalidVariant,
  kInvalidImport,
  kInternalFailure,
  kInvalidZipChecksum,
};

class StrictSpirvPack;
struct StrictSpirvPackLoadResult {
  std::shared_ptr<const StrictSpirvPack> pack;
  StrictSpirvPackError error = StrictSpirvPackError::kNone;
  explicit operator bool() const { return bool(pack); }
};

// Owner-qualified strict consumer: the independently supplied archive hash
// binds an audited cooker + offline spirv-val run, not arbitrary SPIR-V trust.
// Full independent type/layout reflection is NOT performed here. Every archive
// member, declared identity, metadata row and basic import is checked before an
// immutable catalog is returned. No extraction, decompression, guest compiler,
// subprocess, fallback or file I/O after a successful load is performed.
class StrictSpirvPack final {
 public:
  static constexpr size_t kMaximumArchiveBytes = 512 * 1024 * 1024;
  static constexpr size_t kMaximumOwnedPayloadBytes = 512 * 1024 * 1024;
  // Includes repeated references: bounds total basic module-validation work.
  static constexpr size_t kMaximumValidationBytes = 512 * 1024 * 1024;
  static constexpr size_t kMaximumManifestBytes = 16 * 1024 * 1024;
  static constexpr size_t kMaximumProfileBytes = 65536;
  static constexpr size_t kMaximumMembers = 4098;
  static constexpr size_t kMaximumVariants = 4096;
  static constexpr size_t kMaximumJsonDepth = 64;
  struct Variant {
    std::string source_sha256;
    xenos::ShaderType stage{};
    u64 modification = 0;
    // Identical module + ordered metadata publications share owned storage.
    // Copy *payload into ImportOwned only when creating a live translation.
    std::shared_ptr<const SPIRVShader::OwnedSpirvImport> payload;
  };

  // Result pointers remain valid while a shared_ptr to this pack is retained.
  // Concurrent const lookup is safe. There are no post-load mutations.
  const Variant* Find(std::string_view source_sha256, xenos::ShaderType stage,
                      u64 modification) const noexcept;
  size_t variant_count() const { return variants_.size(); }
  size_t owned_payload_bytes() const { return owned_payload_bytes_; }
  const std::string& archive_sha256() const { return archive_sha256_; }
  const std::string& profile_sha256() const { return profile_sha256_; }
  const std::string& sdk_identity() const { return sdk_identity_; }
  const std::string& media_sha256() const { return media_sha256_; }

 private:
  friend StrictSpirvPackLoadResult LoadStrictSpirvPackBytes(std::span<const u8>, std::string_view,
                                                            std::string_view, std::string_view);
  using Key = std::tuple<std::string, xenos::ShaderType, u64>;
  struct KeyCompare {
    using is_transparent = void;
    template <typename A, typename B>
    bool operator()(const A& a, const B& b) const noexcept {
      const int hash_order =
          std::string_view(std::get<0>(a)).compare(std::string_view(std::get<0>(b)));
      if (hash_order)
        return hash_order < 0;
      if (std::get<1>(a) != std::get<1>(b))
        return std::get<1>(a) < std::get<1>(b);
      return std::get<2>(a) < std::get<2>(b);
    }
  };
  std::map<Key, Variant, KeyCompare> variants_;
  size_t owned_payload_bytes_ = 0;
  std::string archive_sha256_, profile_sha256_, sdk_identity_, media_sha256_;
};

StrictSpirvPackLoadResult LoadStrictSpirvPack(const std::filesystem::path& path,
                                              std::string_view expected_archive_sha256,
                                              std::string_view expected_sdk_identity,
                                              std::string_view live_profile_canonical);

// Bounded in-memory equivalent, also useful to exercise synthetic archive
// fixtures. Input bytes need live only for this call; output owns all payloads.
StrictSpirvPackLoadResult LoadStrictSpirvPackBytes(std::span<const u8> archive,
                                                   std::string_view expected_archive_sha256,
                                                   std::string_view expected_sdk_identity,
                                                   std::string_view live_profile_canonical);

}  // namespace rex::gpu
