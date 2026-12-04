/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#pragma once

#include <atomic>
#include <mutex>
#include <vector>

#include "gpu/xenos/pipeline/shader/shader.h"
#include "gpu/xenos/pipeline/shader/spirv_translator.h"
#include <rex/xenos/fetch.h>
#include <rex/xenos/state.h>

namespace rex::gpu {

class SPIRVShader : public Shader {
 public:
  // THP8: checked owned SPIR-V import (fork 0090). Full width wire independent records, so an
  // invalid value is never silently truncated by the compact runtime bit fields. The order is the
  // descriptor order.
  struct ImportTextureBinding {
    u32 fetch_constant = 0;
    u32 dimension = 0;
    u32 is_signed = 0;
  };
  struct ImportSamplerBinding {
    u32 fetch_constant = 0;
    u32 mag_filter = 0;
    u32 min_filter = 0;
    u32 mip_filter = 0;
    u32 aniso_filter = 0;
  };
  struct OwnedSpirvImport {
    std::vector<u8> binary;
    std::vector<ImportTextureBinding> texture_bindings;
    std::vector<ImportSamplerBinding> sampler_bindings;
    u32 used_texture_mask = 0;
  };
  // NOLINTNEXTLINE(performance-enum-size)
  enum class ImportResult {
    kImported,
    kAlreadyImported,
    kInvalidBinary,
    kInvalidMetadata,
    kUnsupportedStage,
    kBindingsConflict,
    kTranslationConflict,
    /** Success of the nonpublishing ValidateOwnedImport only. */
    kValid,
  };
  static constexpr size_t kMaxImportBinaryBytes = 16 * 1024 * 1024;
  static constexpr size_t kMaxImportTextureBindings = 256;
  static constexpr size_t kMaxImportSamplerBindings = 1024;

  /**
   * The bounded checks shared by the prelaunch pack loader and ImportOwned. Publishes nothing,
   * creates no shader module and proves no external profile, hash or reflection obligation.
   * kValid means only that these local checks passed.
   */
  static ImportResult ValidateOwnedImport(const OwnedSpirvImport& input, xenos::ShaderType stage,
                                          u64 modification);

  class SPIRVTranslation : public Translation {
   public:
    explicit SPIRVTranslation(SPIRVShader& shader, u64 modification)
        : Translation(shader, modification) {}

    /**
     * THP8: checked ownership and publication foundation, not a pack trust boundary. The caller
     * validates full SPIR-V semantics and reflection, content hashes, microcode and modification
     * identity, the enabled device profile, the descriptor and system constant ABI and the
     * complete pack before activation. No compiler or fallback runs here. Ordinary vertex and
     * fragment only; specialization constants are rejected. Concurrent imports and readers of
     * stable objects and different variants are supported. Native compilation of the same
     * translation, translation map mutation and lifetime stay caller serialized. A failed import
     * leaves all published state intact, and an identical retry never revives invalidated code.
     */
    ImportResult ImportOwned(OwnedSpirvImport input);
    /**
     * imported_ is immutable after publication; an acquire IsTranslated() makes its earlier write
     * visible. Native translations never set it.
     */
    bool IsOwnedImport() const { return IsTranslated() && imported_; }

   private:
    friend class SPIRVShaderTranslator;
    void RejectBindings() { Invalidate(); }
    /** Protected by the owning shader's bindings mutex. */
    bool imported_ = false;
  };

  explicit SPIRVShader(xenos::ShaderType shader_type, u64 ucode_data_hash, const u32* ucode_dwords,
                       size_t ucode_dword_count,
                       std::endian ucode_source_endian = std::endian::big);

  struct TranslatedTextureBinding {
    u32 fetch_constant : 5;
    xenos::FetchOpDimension dimension : 2;
    u32 is_signed : 1;
  };
  // Safe to hash and compare with memcmp for layout hashing.
  const std::vector<TranslatedTextureBinding>& GetTextureBindingsAfterTranslation() const {
    if (bindings_ready_.load(std::memory_order_acquire)) {
      return translated_texture_bindings_;
    }
    static const std::vector<TranslatedTextureBinding> empty;
    return empty;
  }
  u32 GetUsedTextureMaskAfterTranslation() const {
    return bindings_ready_.load(std::memory_order_acquire) ? used_texture_mask_ : 0;
  }

  struct SamplerBinding {
    u32 fetch_constant : 5;
    xenos::TextureFilter mag_filter : 2;
    xenos::TextureFilter min_filter : 2;
    xenos::TextureFilter mip_filter : 2;
    xenos::AnisoFilter aniso_filter : 3;
  };
  const std::vector<SamplerBinding>& GetSamplerBindingsAfterTranslation() const {
    if (bindings_ready_.load(std::memory_order_acquire)) {
      return sampler_bindings_;
    }
    static const std::vector<SamplerBinding> empty;
    return empty;
  }
  /** THP8: true once the bindings of the first successful translation or import are published. */
  bool AreBindingsReady() const { return bindings_ready_.load(std::memory_order_acquire); }

 protected:
  std::unique_ptr<Translation> CreateTranslationInstance(u64 modification) override;

 private:
  friend class SPIRVShaderTranslator;

  /**
   * THP8: publishes once, or compares every ordered field with the immutable publication. Native
   * variant translation and imports share this serialization point (replaces the atomic_flag).
   */
  bool PublishBindings(std::vector<TranslatedTextureBinding> textures,
                       std::vector<SamplerBinding> samplers, u32 used_mask);
  bool PublishBindingsLocked(std::vector<TranslatedTextureBinding> textures,
                             std::vector<SamplerBinding> samplers, u32 used_mask);
  mutable std::mutex bindings_mutex_;
  std::atomic<bool> bindings_ready_{false};
  std::vector<TranslatedTextureBinding> translated_texture_bindings_;
  std::vector<SamplerBinding> sampler_bindings_;
  u32 used_texture_mask_ = 0;
};

}  // namespace rex::gpu
