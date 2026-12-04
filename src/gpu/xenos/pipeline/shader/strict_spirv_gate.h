/**
 * @file        gpu/xenos/pipeline/shader/strict_spirv_gate.h
 * @brief       Strict SPIR-V scope, identity and proof helpers (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <bit>
#include <atomic>
#include <cstdint>
#include <span>
#include <string>
#include <rex/crypto/sha256.h>
#include <rex/gpu/guest_gpu_lifecycle.h>
#include "gpu/xenos/pipeline/shader/spirv_translator.h"

namespace rex::gpu {
struct StrictSpirvProofCounters {
  std::atomic<u64> imports{0}, guest_modules{0}, real_pipelines{0}, native_translations{0};
  std::atomic<bool> saturated{false};
  void Increment(std::atomic<u64>& counter) noexcept {
    u64 old = counter.load(std::memory_order_relaxed);
    while (old != UINT64_MAX) {
      if (counter.compare_exchange_weak(old, old + 1, std::memory_order_relaxed))
        return;
    }
    saturated.store(true, std::memory_order_relaxed);
  }
};

// Failed exits, including exceptions, latch only a fixed size atomic record.
// No logging, callbacks, waits or allocations in the failure path.
class StrictSpirvFailureGuard final {
 public:
  StrictSpirvFailureGuard(GuestGpuLifecycle* lifecycle, GuestGpuFatalRecord record) noexcept
      : lifecycle_(lifecycle && lifecycle->strict() ? lifecycle : nullptr), record_(record) {}
  ~StrictSpirvFailureGuard() {
    if (lifecycle_) {
      lifecycle_->ReportFatal(record_);
    }
  }
  StrictSpirvFailureGuard(const StrictSpirvFailureGuard&) = delete;
  StrictSpirvFailureGuard& operator=(const StrictSpirvFailureGuard&) = delete;
  bool Finish(bool success = true) noexcept {
    if (success) {
      lifecycle_ = nullptr;
    }
    return success;
  }

 private:
  GuestGpuLifecycle* lifecycle_;
  GuestGpuFatalRecord record_;
};

inline bool StrictSpirvOrdinaryScope(xenos::ShaderType stage, u64 modification, bool memexport,
                                     bool interlock) {
  if (memexport || interlock)
    return false;
  if (stage == xenos::ShaderType::kPixel)
    return true;
  if (stage != xenos::ShaderType::kVertex || (modification >> 32))
    return false;
  return SPIRVShaderTranslator::Modification(modification).vertex.host_vertex_shader_type ==
         Shader::HostVertexShaderType::kVertex;
}

// Owned words are native-order; guest and .xsh inputs are big-endian.
// An XXH hit is not identity proof: compare the exact stage and all words.
inline bool StrictSpirvShaderIdentity(xenos::ShaderType stored_stage, std::span<const u32> stored,
                                      xenos::ShaderType input_stage, std::span<const u32> input) {
  if (stored_stage != input_stage || stored.size() != input.size())
    return false;
  for (size_t i = 0; i < stored.size(); ++i) {
    u32 word = input[i];
    if constexpr (std::endian::native == std::endian::little) {
      word = (word >> 24) | ((word >> 8) & 0xff00) | ((word << 8) & 0xff0000) | (word << 24);
    }
    if (stored[i] != word)
      return false;
  }
  return true;
}

// Cook identity is SHA-256 of little-endian DumpUcode words, not raw structs.
inline std::string StrictSpirvSourceSha256(std::span<const u32> words) {
  std::string bytes;
  bytes.reserve(words.size() * 4);
  for (u32 word : words) {
    for (unsigned shift = 0; shift < 32; shift += 8)
      bytes.push_back(char(word >> shift));
  }
  return crypto::sha256(bytes);
}
}  // namespace rex::gpu
