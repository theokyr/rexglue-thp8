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

#include <cstring>
#include <set>
#include <tuple>

#include "gpu/xenos/pipeline/shader/spirv.h"

namespace rex::gpu {

// THP8: checked owned SPIR-V import and binding publication (fork 1b137b2a 0090).
namespace {

// Decode little-endian bytes without requiring caller alignment or aliasing.
u32 Word(const std::vector<u8>& bytes, size_t word) {
  const u8* p = bytes.data() + word * 4;
  return u32(p[0]) | (u32(p[1]) << 8) | (u32(p[2]) << 16) | (u32(p[3]) << 24);
}

bool CheckModule(const std::vector<u8>& bytes, u32 execution_model) {
  if (bytes.size() < 20 || bytes.size() > SPIRVShader::kMaxImportBinaryBytes || (bytes.size() & 3))
    return false;
  u32 version = Word(bytes, 1), bound = Word(bytes, 3);
  if (Word(bytes, 0) != 0x07230203 || (version & 0xFFFF00FF) != 0x00010000 ||
      ((version >> 8) & 0xFF) > 6 || !bound || bound > 0x003FFFFF || Word(bytes, 4)) {
    return false;
  }
  size_t words = bytes.size() / 4;
  u32 entry_id = 0;
  bool memory_model = false, shader_capability = false, in_function = false;
  bool entry_function = false;
  // Full def-use/type/layout validation belongs to the external SPIR-V validator.
  for (size_t pos = 5; pos < words;) {
    u32 instruction = Word(bytes, pos);
    u32 count = instruction >> 16, opcode = instruction & 0xFFFF;
    if (!count || count > words - pos)
      return false;
    if (opcode == 14) {  // OpMemoryModel: logical GLSL450 in this narrow contract.
      if (count != 3 || memory_model || Word(bytes, pos + 1) != 0 || Word(bytes, pos + 2) != 1)
        return false;
      memory_model = true;
    } else if (opcode == 15) {  // OpEntryPoint, exactly one NUL-terminated "main".
      if (entry_id || count < 5 || Word(bytes, pos + 1) != execution_model ||
          Word(bytes, pos + 3) != 0x6E69616D || Word(bytes, pos + 4) != 0)
        return false;
      entry_id = Word(bytes, pos + 2);
      if (!entry_id || entry_id >= bound)
        return false;
      for (size_t i = 5; i < count; ++i) {
        u32 interface_id = Word(bytes, pos + i);
        if (!interface_id || interface_id >= bound)
          return false;
      }
    } else if (opcode == 17) {  // OpCapability.
      if (count != 2)
        return false;
      shader_capability |= Word(bytes, pos + 1) == 1;
    } else if (opcode >= 48 && opcode <= 52) {  // OpSpecConstant*.
      return false;
    } else if (opcode == 71) {  // OpDecorate: no SpecId specialization contract.
      if (count < 3 || Word(bytes, pos + 2) == 1)
        return false;
    } else if (opcode == 72) {  // OpMemberDecorate.
      if (count < 4 || Word(bytes, pos + 3) == 1)
        return false;
    } else if (opcode == 54) {  // OpFunction.
      if (count != 5 || in_function)
        return false;
      u32 id = Word(bytes, pos + 2);
      if (!id || id >= bound)
        return false;
      if (id == entry_id) {
        if (entry_function)
          return false;
        entry_function = true;
      }
      in_function = true;
    } else if (opcode == 56) {  // OpFunctionEnd.
      if (count != 1 || !in_function)
        return false;
      in_function = false;
    }
    pos += count;
  }
  return entry_id && entry_function && memory_model && shader_capability && !in_function;
}

template <typename T>
auto TextureKey(const T& value) {
  return std::tuple(u32(value.fetch_constant), u32(value.dimension), u32(value.is_signed));
}
template <typename T>
auto SamplerKey(const T& value) {
  return std::tuple(u32(value.fetch_constant), u32(value.mag_filter), u32(value.min_filter),
                    u32(value.mip_filter), u32(value.aniso_filter));
}

bool CheckBindings(const SPIRVShader::OwnedSpirvImport& input) {
  if (input.texture_bindings.size() > SPIRVShader::kMaxImportTextureBindings ||
      input.sampler_bindings.size() > SPIRVShader::kMaxImportSamplerBindings)
    return false;
  u32 mask = 0;
  std::set<std::tuple<u32, u32, u32>> textures;
  for (const auto& t : input.texture_bindings) {
    if (t.fetch_constant >= 32 || t.dimension > 3 || t.is_signed > 1 ||
        !textures.insert(TextureKey(t)).second)
      return false;
    mask |= u32(1) << t.fetch_constant;
  }
  if (mask != input.used_texture_mask)
    return false;
  std::set<std::tuple<u32, u32, u32, u32, u32>> samplers;
  for (const auto& s : input.sampler_bindings) {
    if (s.fetch_constant >= 32 || !(mask & (u32(1) << s.fetch_constant)) || s.mag_filter > 3 ||
        s.mag_filter == 2 || s.min_filter > 3 || s.min_filter == 2 || s.mip_filter > 3 ||
        s.aniso_filter > 7 || s.aniso_filter == 6 || !samplers.insert(SamplerKey(s)).second)
      return false;
  }
  return true;
}

}  // namespace

SPIRVShader::ImportResult SPIRVShader::ValidateOwnedImport(const OwnedSpirvImport& input,
                                                           xenos::ShaderType stage,
                                                           u64 modification) {
  u32 execution_model;
  if (stage == xenos::ShaderType::kVertex) {
    // This foundation deliberately excludes host vertex expansion/domain types.
    if (modification >> 32)
      return ImportResult::kUnsupportedStage;
    execution_model = 0;
  } else if (stage == xenos::ShaderType::kPixel) {
    execution_model = 4;
  } else {
    return ImportResult::kUnsupportedStage;
  }
  if (!CheckModule(input.binary, execution_model))
    return ImportResult::kInvalidBinary;
  if (!CheckBindings(input))
    return ImportResult::kInvalidMetadata;
  return ImportResult::kValid;
}

SPIRVShader::ImportResult SPIRVShader::SPIRVTranslation::ImportOwned(OwnedSpirvImport input) {
  auto& owner = static_cast<SPIRVShader&>(GetShader());
  auto validation = ValidateOwnedImport(input, owner.GetType(), GetModification());
  if (validation != ImportResult::kValid)
    return validation;
  std::vector<TranslatedTextureBinding> textures;
  std::vector<SamplerBinding> samplers;
  textures.reserve(input.texture_bindings.size());
  samplers.reserve(input.sampler_bindings.size());
  for (const auto& t : input.texture_bindings) {
    TranslatedTextureBinding binding;
    std::memset(&binding, 0, sizeof(binding));
    binding.fetch_constant = t.fetch_constant;
    binding.dimension = xenos::FetchOpDimension(t.dimension);
    binding.is_signed = t.is_signed;
    textures.push_back(binding);
  }
  for (const auto& s : input.sampler_bindings) {
    SamplerBinding binding;
    std::memset(&binding, 0, sizeof(binding));
    binding.fetch_constant = s.fetch_constant;
    binding.mag_filter = xenos::TextureFilter(s.mag_filter);
    binding.min_filter = xenos::TextureFilter(s.min_filter);
    binding.mip_filter = xenos::TextureFilter(s.mip_filter);
    binding.aniso_filter = xenos::AnisoFilter(s.aniso_filter);
    samplers.push_back(binding);
  }
  std::lock_guard lock(owner.bindings_mutex_);
  if (IsTranslated()) {
    if (!imported_ || !IsValid() || GetTranslatedBinary() != input.binary) {
      return ImportResult::kTranslationConflict;
    }
    return owner.PublishBindingsLocked(std::move(textures), std::move(samplers),
                                       input.used_texture_mask)
               ? ImportResult::kAlreadyImported
               : ImportResult::kBindingsConflict;
  }
  if (!owner.PublishBindingsLocked(std::move(textures), std::move(samplers),
                                   input.used_texture_mask))
    return ImportResult::kBindingsConflict;
  imported_ = true;
  PublishOwnedBinary(std::move(input.binary));
  return ImportResult::kImported;
}

bool SPIRVShader::PublishBindings(std::vector<TranslatedTextureBinding> textures,
                                  std::vector<SamplerBinding> samplers, u32 used_mask) {
  std::lock_guard lock(bindings_mutex_);
  return PublishBindingsLocked(std::move(textures), std::move(samplers), used_mask);
}

bool SPIRVShader::PublishBindingsLocked(std::vector<TranslatedTextureBinding> textures,
                                        std::vector<SamplerBinding> samplers, u32 used_mask) {
  if (bindings_ready_.load(std::memory_order_relaxed)) {
    if (used_mask != used_texture_mask_ || textures.size() != translated_texture_bindings_.size() ||
        samplers.size() != sampler_bindings_.size())
      return false;
    for (size_t i = 0; i < textures.size(); ++i) {
      if (TextureKey(textures[i]) != TextureKey(translated_texture_bindings_[i]))
        return false;
    }
    for (size_t i = 0; i < samplers.size(); ++i) {
      if (SamplerKey(samplers[i]) != SamplerKey(sampler_bindings_[i]))
        return false;
    }
    return true;
  }
  translated_texture_bindings_ = std::move(textures);
  sampler_bindings_ = std::move(samplers);
  used_texture_mask_ = used_mask;
  bindings_ready_.store(true, std::memory_order_release);
  return true;
}

SPIRVShader::SPIRVShader(xenos::ShaderType shader_type, u64 ucode_data_hash,
                         const u32* ucode_dwords, size_t ucode_dword_count,
                         std::endian ucode_source_endian)
    : Shader(shader_type, ucode_data_hash, ucode_dwords, ucode_dword_count, ucode_source_endian) {}

std::unique_ptr<Shader::Translation> SPIRVShader::CreateTranslationInstance(u64 modification) {
  return std::make_unique<SPIRVTranslation>(*this, modification);
}

}  // namespace rex::gpu
