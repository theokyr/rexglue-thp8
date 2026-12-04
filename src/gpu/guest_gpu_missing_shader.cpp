/**
 * @file        gpu\/guest_gpu_missing_shader.cpp
 * @brief       Strict mode first missing shader capture (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include <rex/gpu/guest_gpu_missing_shader.h>
#include <rex/gpu/guest_gpu_lifecycle.h>
#include <rex/crypto/sha256.h>
#include <xxhash.h>

#include <array>
#include <limits>
#include <memory>
#include <new>
#include <string_view>
#if defined(__linux__)
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#else
// The export helpers below are used only by the Linux export path.
#pragma clang diagnostic ignored "-Wunused-function"
#endif

namespace rex::gpu {
namespace {
[[maybe_unused]] bool Sha(std::string_view value) {
  if (value.size() != 64)
    return false;
  for (char c : value)
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')))
      return false;
  return true;
}
[[maybe_unused]] bool SdkIdentity(std::string_view value) {
  if (value.empty() || value.size() > 256)
    return false;
  for (char c : value)
    if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' ||
          c == '-' || c == '_' || c == ':'))
      return false;
  return true;
}
[[maybe_unused]] std::string Hex64(u64 value) {
  std::string result(16, '0');
  constexpr char digits[] = "0123456789abcdef";
  for (size_t i = 0; i < 16; ++i)
    result[15 - i] = digits[(value >> (i * 4)) & 15];
  return result;
}
#if defined(__linux__)
struct Fd {
  int value = -1;
  explicit Fd(int fd = -1) noexcept : value(fd) {}
  ~Fd() {
    if (value >= 0)
      ::close(value);
  }
  Fd(const Fd&) = delete;
  Fd& operator=(const Fd&) = delete;
  int Release() noexcept {
    const int fd = value;
    value = -1;
    return fd;
  }
};
// Walk without following any symlink. The final parent is held by descriptor,
// must be owned by this uid and not writable by group/others. Ancestors may
// include /tmp; no process-global cwd, path deletion or extracted member name.
bool PrepareDirectory(const std::string& path, int& parent_out, int& directory_out) {
  if (path.empty() || path.size() > 4096 || path.front() != '/' || path.back() == '/' ||
      path.find('\0') != std::string::npos)
    return false;
  Fd parent(::open("/", O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
  if (parent.value < 0)
    return false;
  size_t start = 1;
  for (;;) {
    const auto slash = path.find('/', start);
    const auto part = path.substr(start, slash == std::string::npos ? slash : slash - start);
    if (part.empty() || part == "." || part == ".." || part.size() > 255)
      return false;
    if (slash == std::string::npos) {
      struct stat st{};
      if (::fstat(parent.value, &st) || !S_ISDIR(st.st_mode) || st.st_uid != ::geteuid() ||
          (st.st_mode & 0022) || ::mkdirat(parent.value, part.c_str(), 0700))
        return false;
      Fd directory(
          ::openat(parent.value, part.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
      if (directory.value < 0 || ::fstat(directory.value, &st) || !S_ISDIR(st.st_mode) ||
          st.st_uid != ::geteuid() || (st.st_mode & 0777) != 0700)
        return false;
      parent_out = parent.Release();
      directory_out = directory.Release();
      return true;
    }
    Fd next(::openat(parent.value, part.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
    if (next.value < 0)
      return false;
    ::close(parent.Release());
    parent.value = next.Release();
    start = slash + 1;
  }
}
bool WriteExclusive(int directory, const char* name, std::string_view bytes) {
  Fd file(::openat(directory, name, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600));
  if (file.value < 0)
    return false;
  size_t offset = 0;
  unsigned interruptions = 0;
  while (offset < bytes.size()) {
    const auto written = ::write(file.value, bytes.data() + offset, bytes.size() - offset);
    if (written < 0 && errno == EINTR && ++interruptions <= 16)
      continue;
    if (written <= 0)
      return false;
    offset += size_t(written);
  }
  if (::fsync(file.value))
    return false;
  return ::close(file.Release()) == 0;
}
#endif
}  // namespace

struct GuestGpuMissingShaderCapture::Impl {
  GuestGpuMissingShaderConfig config;
  std::array<u8, kMaxSourceBytes> source{};
  GuestGpuMissingShaderSnapshot snapshot;
  std::atomic<u32> state{0}, export_claim{0};
  int parent_fd = -1, directory_fd = -1;
  ~Impl() {
#if defined(__linux__)
    if (directory_fd >= 0)
      ::close(directory_fd);
    if (parent_fd >= 0)
      ::close(parent_fd);
#endif
  }
};
GuestGpuMissingShaderCapture::~GuestGpuMissingShaderCapture() {
  delete impl_.load(std::memory_order_relaxed);
}
GuestGpuMissingShaderConfigureResult GuestGpuMissingShaderCapture::Configure(
    const GuestGpuMissingShaderConfig& config) noexcept {
  using R = GuestGpuMissingShaderConfigureResult;
  if (config.directory.empty())
    return R::kDisabled;
  u32 expected = 0;
  if (!configure_claim_.compare_exchange_strong(expected, 1))
    return R::kAlreadyConfigured;
#if !defined(__linux__)
  return R::kUnsupportedPlatform;
#else
  try {
    if (config.directory.size() > 4096 || config.canonical_profile.empty() ||
        config.canonical_profile.size() > kMaxProfileBytes ||
        config.canonical_profile.front() != '{' || config.canonical_profile.back() != '\n' ||
        !Sha(config.pack_sha256) || !Sha(config.profile_sha256) || !Sha(config.media_sha256) ||
        !SdkIdentity(config.sdk_identity) ||
        crypto::sha256(config.canonical_profile) != config.profile_sha256)
      return R::kInvalidConfig;
    auto owned = std::make_unique<Impl>();
    owned->config = config;
    if (!PrepareDirectory(config.directory, owned->parent_fd, owned->directory_fd))
      return R::kDirectoryFailure;
    impl_.store(owned.release(), std::memory_order_release);
    return R::kConfigured;
  } catch (const std::bad_alloc&) {
    return R::kAllocationFailure;
  } catch (...) {
    return R::kInvalidConfig;
  }
#endif
}
GuestGpuMissingShaderCaptureResult GuestGpuMissingShaderCapture::TryCapture(
    std::span<const u32> words, u32 stage, u64 modification, u64 guest_be_xxh3_64) noexcept {
  using R = GuestGpuMissingShaderCaptureResult;
  auto* owned = impl_.load(std::memory_order_acquire);
  if (!owned)
    return R::kDisabled;
  u32 expected = 0;
  if (!owned->state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel))
    return R::kAlreadyCaptured;
  auto& snapshot = owned->snapshot;
  snapshot.stage = stage;
  snapshot.modification = modification;
  snapshot.guest_be_xxh3_64 = guest_be_xxh3_64;
  snapshot.word_count = words.size();
  snapshot.status = stage > 1                            ? R::kUnsupportedStage
                    : words.empty()                      ? R::kEmptySource
                    : words.size() > kMaxSourceBytes / 4 ? R::kOversize
                                                         : R::kCaptured;
  if (snapshot.status == R::kCaptured) {
    size_t offset = 0;
    for (u32 word : words)
      for (unsigned shift = 0; shift < 32; shift += 8)
        owned->source[offset++] = u8(word >> shift);
    snapshot.source_le = std::span<const u8>(owned->source.data(), offset);
  }
  owned->state.store(2, std::memory_order_release);
  return snapshot.status;
}
bool GuestGpuMissingShaderCapture::CopySnapshot(
    GuestGpuMissingShaderSnapshot& snapshot) const noexcept {
  auto* owned = impl_.load(std::memory_order_acquire);
  if (!owned || owned->state.load(std::memory_order_acquire) != 2)
    return false;
  snapshot = owned->snapshot;
  return true;
}
GuestGpuMissingShaderExportResult GuestGpuMissingShaderCapture::ExportAfterWatchdog(
    bool watchdog_armed, const GuestGpuFatalRecord* fatal) noexcept {
  using E = GuestGpuMissingShaderExportResult;
  auto* owned = impl_.load(std::memory_order_acquire);
  if (!owned)
    return E::kDisabled;
  if (!watchdog_armed)
    return E::kWatchdogNotArmed;
  const auto state = owned->state.load(std::memory_order_acquire);
  if (!state)
    return E::kNoSnapshot;
  if (state != 2)
    return E::kNotReady;
  u32 expected = 0;
  if (!owned->export_claim.compare_exchange_strong(expected, 1))
    return E::kAlreadyAttempted;
#if !defined(__linux__)
  (void)fatal;
  return E::kIoFailure;
#else
  try {
    const auto& s = owned->snapshot;
    const auto& c = owned->config;
    const bool captured = s.status == GuestGpuMissingShaderCaptureResult::kCaptured;
    const bool fatal_matches =
        fatal && fatal->reason == GuestGpuFatalReason::kVariantMissing && fatal->stage == s.stage &&
        fatal->shader_hash == s.guest_be_xxh3_64 && fatal->modification == s.modification;
    const std::string_view source(reinterpret_cast<const char*>(s.source_le.data()),
                                  s.source_le.size());
    std::string source_sha, computed_xxh;
    bool hash_matches = false;
    if (captured) {
      source_sha = crypto::sha256(source);
      std::string big_endian(source.size(), '\0');
      for (size_t i = 0; i < source.size(); i += 4)
        for (size_t j = 0; j < 4; ++j)
          big_endian[i + j] = source[i + 3 - j];
      const u64 xxh = XXH3_64bits(big_endian.data(), big_endian.size());
      computed_xxh = Hex64(xxh);
      hash_matches = xxh == s.guest_be_xxh3_64;
    }
    const auto result = !fatal_matches  ? E::kSuperseded
                        : !captured     ? E::kRejectedCapture
                        : !hash_matches ? E::kSourceHashMismatch
                                        : E::kExported;
    const char* status = result == E::kExported          ? "complete"
                         : result == E::kSuperseded      ? "superseded"
                         : result == E::kRejectedCapture ? "rejected_capture"
                                                         : "source_hash_mismatch";
    const char* capture_status =
        captured                                                       ? "captured"
        : s.status == GuestGpuMissingShaderCaptureResult::kEmptySource ? "empty_source"
        : s.status == GuestGpuMissingShaderCaptureResult::kOversize    ? "oversize"
                                                                       : "unsupported_stage";
    const auto nullable = [](const std::string& value) {
      return value.empty() ? std::string("null") : "\"" + value + "\"";
    };
    std::string receipt =
        "{\"schema\":\"rex.strict-missing-shader-capture/v1\",\"status\":\"" + std::string(status) +
        "\",\"capture_status\":\"" + capture_status +
        "\",\"source_encoding\":\"canonical-little-endian-u32\","
        "\"guest_hash_algorithm\":\"XXH3_64\","
        "\"source_file\":" +
        std::string(captured ? "\"source.ucode\"" : "null") +
        ",\"profile_file\":\"profile.json\",\"source_sha256\":" + nullable(source_sha) +
        ",\"source_word_count\":" + std::to_string(s.word_count) + ",\"source_byte_length\":" +
        (s.word_count <= std::numeric_limits<u64>::max() / 4 ? std::to_string(s.word_count * 4)
                                                             : "null") +
        ",\"stored_source_byte_length\":" + std::to_string(source.size()) +
        ",\"profile_byte_length\":" + std::to_string(c.canonical_profile.size()) +
        ",\"guest_be_xxh3_64\":\"" + Hex64(s.guest_be_xxh3_64) +
        "\",\"computed_guest_be_xxh3_64\":" + nullable(computed_xxh) +
        ",\"source_hash_matches\":" + (hash_matches ? "true" : "false") + ",\"profile_sha256\":\"" +
        c.profile_sha256 + "\",\"pack_sha256\":\"" + c.pack_sha256 + "\",\"media_sha256\":\"" +
        c.media_sha256 + "\",\"sdk_identity\":\"" + c.sdk_identity +
        "\",\"stage\":" + std::to_string(s.stage) + ",\"modification\":\"" + Hex64(s.modification) +
        "\",\"fatal_matches_capture\":" + (fatal_matches ? "true" : "false") +
        ",\"winning_fatal\":";
    if (fatal)
      receipt += "{\"reason\":" + std::to_string(u32(fatal->reason)) +
                 ",\"detail\":" + std::to_string(fatal->detail) +
                 ",\"stage\":" + std::to_string(fatal->stage) + ",\"modification\":\"" +
                 Hex64(fatal->modification) + "\",\"guest_be_xxh3_64\":\"" +
                 Hex64(fatal->shader_hash) + "\"}";
    else
      receipt += "null";
    receipt += "}\n";
    // Data bodies first, durable directory entries next, commit receipt LAST.
    // Never delete on failure: receipt/body hashes + status define acceptance.
    if (!WriteExclusive(owned->directory_fd, "profile.json", c.canonical_profile) ||
        (captured && !WriteExclusive(owned->directory_fd, "source.ucode", source)) ||
        ::fsync(owned->directory_fd) ||
        !WriteExclusive(owned->directory_fd, "receipt.json", receipt) ||
        ::fsync(owned->directory_fd) || ::fsync(owned->parent_fd))
      return E::kIoFailure;
    return result;
  } catch (...) {
    return E::kIoFailure;
  }
#endif
}
}  // namespace rex::gpu
