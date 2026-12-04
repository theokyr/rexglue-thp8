/**
 * @file        tests/unit/gpu/guest_gpu_missing_shader_test.cpp
 * @brief       Strict first missing shader capture (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include <rex/platform.h>

#if REX_PLATFORM_LINUX

#include "rex_test.h"
#include <rex/gpu/guest_gpu_lifecycle.h>
#include <rex/gpu/guest_gpu_missing_shader.h>
#include <rex/crypto/sha256.h>
#include <xxhash.h>

#include <array>
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <stdexcept>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <sys/stat.h>
#include <unistd.h>
#endif

using namespace rex::gpu;
using rex::u32;
using rex::u64;
using rex::u8;
namespace {
#if defined(__linux__)
struct PrivateRoot {
  std::filesystem::path path;
  PrivateRoot() {
    auto pattern =
        (std::filesystem::temp_directory_path() / "rex-missing-shader-test-XXXXXX").string();
    std::vector<char> name(pattern.begin(), pattern.end());
    name.push_back(0);
    const auto* made = ::mkdtemp(name.data());
    if (!made)
      throw std::runtime_error("test private directory creation failed");
    path = made;
  }
  ~PrivateRoot() {
    std::error_code error;
    std::filesystem::remove_all(path, error);
  }
  GuestGpuMissingShaderConfig Config(std::string name = "capture") const {
    GuestGpuMissingShaderConfig value;
    value.directory = (path / name).string();
    value.canonical_profile = "{\"synthetic_test_profile\":true}\n";
    value.profile_sha256 = rex::crypto::sha256(value.canonical_profile);
    value.pack_sha256 = std::string(64, '1');
    value.media_sha256 = std::string(64, '2');
    value.sdk_identity = "synthetic-test-sdk";
    return value;
  }
};
std::string Read(const std::filesystem::path& path) {
  std::ifstream stream(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}
uint64_t GuestHash(std::span<const uint32_t> words) {
  std::string bytes;
  for (auto word : words)
    for (int shift = 24; shift >= 0; shift -= 8)
      bytes.push_back(char(word >> shift));
  return XXH3_64bits(bytes.data(), bytes.size());
}
const std::array<uint32_t, 2> kWords{0x12345678, 0x90ABCDEF};
GuestGpuFatalRecord Missing(uint64_t hash, uint64_t modification = 0x123456789ABCDEF0) {
  return {GuestGpuFatalReason::kVariantMissing, 0, hash, modification, 1};
}
#endif
}  // namespace

REX_TEST_CASE("Missing shader capture is absent by default", "[gpu][missing-shader]") {
  GuestGpuLifecycle lifecycle(true);
  GuestGpuMissingShaderSnapshot snapshot;
  CHECK_FALSE(lifecycle.missing_shader_capture().CopySnapshot(snapshot));
  CHECK(lifecycle.missing_shader_capture().Configure({}) ==
        GuestGpuMissingShaderConfigureResult::kDisabled);
  CHECK(lifecycle.missing_shader_capture().TryCapture({}, 0, 0, 0) ==
        GuestGpuMissingShaderCaptureResult::kDisabled);
  CHECK(lifecycle.missing_shader_capture().ExportAfterWatchdog(false, nullptr) ==
        GuestGpuMissingShaderExportResult::kDisabled);
  CHECK_FALSE(lifecycle.HasFatal());
}

#if defined(__linux__)
REX_TEST_CASE("Missing shader uses SDK XXH3 64 not legacy XXH64", "[gpu][missing-shader]") {
  // Published upstream XXH3 empty-input vector; XXH64's empty vector differs.
  CHECK(GuestHash({}) == 0x2D06800538D394C2ULL);
  CHECK(GuestHash({}) != XXH64("", 0, 0));
  // Independently checked with /usr/bin/xxhsum -H3 over 1234567890abcdef BE bytes.
  CHECK(GuestHash(kWords) == 0x099B7D8884664F32ULL);
}

REX_TEST_CASE("Missing shader captures copied canonical LE bytes once without changing fatal",
              "[gpu][missing-shader]") {
  PrivateRoot root;
  auto config = root.Config();
  GuestGpuLifecycle lifecycle(true);
  auto& capture = lifecycle.missing_shader_capture();
  REQUIRE(capture.Configure(config) == GuestGpuMissingShaderConfigureResult::kConfigured);
  CHECK(capture.Configure(config) == GuestGpuMissingShaderConfigureResult::kAlreadyConfigured);
  CHECK(capture.ExportAfterWatchdog(true, nullptr) ==
        GuestGpuMissingShaderExportResult::kNoSnapshot);
  auto words = kWords;
  const auto hash = GuestHash(words);
  REQUIRE(capture.TryCapture(words, 1, 0x123456789ABCDEF0, hash) ==
          GuestGpuMissingShaderCaptureResult::kCaptured);
  words.fill(0);
  config.canonical_profile.clear();
  REQUIRE(lifecycle.ReportFatal(Missing(hash)));
  GuestGpuMissingShaderSnapshot snapshot;
  REQUIRE(capture.CopySnapshot(snapshot));
  CHECK(snapshot.stage == 1);
  CHECK(snapshot.modification == 0x123456789ABCDEF0);
  CHECK(snapshot.guest_be_xxh3_64 == hash);
  CHECK(snapshot.word_count == 2);
  const std::array<uint8_t, 8> expected{0x78, 0x56, 0x34, 0x12, 0xEF, 0xCD, 0xAB, 0x90};
  REQUIRE(snapshot.source_le.size() == expected.size());
  CHECK(std::equal(snapshot.source_le.begin(), snapshot.source_le.end(), expected.begin()));
  CHECK(capture.TryCapture(words, 0, 0, 0) == GuestGpuMissingShaderCaptureResult::kAlreadyCaptured);
  GuestGpuFatalRecord fatal;
  REQUIRE(lifecycle.CopyFatal(fatal));
  CHECK(fatal.shader_hash == hash);
  CHECK(capture.ExportAfterWatchdog(false, &fatal) ==
        GuestGpuMissingShaderExportResult::kWatchdogNotArmed);
  CHECK_FALSE(std::filesystem::exists(root.path / "capture/receipt.json"));
  REQUIRE(capture.ExportAfterWatchdog(true, &fatal) ==
          GuestGpuMissingShaderExportResult::kExported);
  CHECK(capture.ExportAfterWatchdog(true, &fatal) ==
        GuestGpuMissingShaderExportResult::kAlreadyAttempted);
  CHECK(Read(root.path / "capture/source.ucode") ==
        std::string(reinterpret_cast<const char*>(expected.data()), expected.size()));
  CHECK(Read(root.path / "capture/profile.json") == root.Config().canonical_profile);
  const auto receipt = Read(root.path / "capture/receipt.json");
  CHECK(receipt.find("\"schema\":\"rex.strict-missing-shader-capture/v1\"") != std::string::npos);
  CHECK(receipt.find("\"status\":\"complete\"") != std::string::npos);
  CHECK(receipt.find("\"fatal_matches_capture\":true") != std::string::npos);
  CHECK(receipt.find("\"source_hash_matches\":true") != std::string::npos);
  CHECK(receipt.find(rex::crypto::sha256(Read(root.path / "capture/source.ucode"))) !=
        std::string::npos);
  struct stat info{};
  REQUIRE(::stat((root.path / "capture").c_str(), &info) == 0);
  CHECK((info.st_mode & 0777) == 0700);
  for (auto name : {"source.ucode", "profile.json", "receipt.json"}) {
    REQUIRE(::stat((root.path / "capture" / name).c_str(), &info) == 0);
    CHECK((info.st_mode & 0777) == 0600);
  }
}

REX_TEST_CASE("Missing shader bounds publish rejection without touching source memory",
              "[gpu][missing-shader]") {
  for (unsigned case_index = 0; case_index < 3; ++case_index) {
    PrivateRoot root;
    GuestGpuMissingShaderCapture capture;
    REQUIRE(capture.Configure(root.Config()) == GuestGpuMissingShaderConfigureResult::kConfigured);
    std::vector<uint32_t> source(
        case_index == 1 ? GuestGpuMissingShaderCapture::kMaxSourceBytes / 4 + 1 : 0);
    const auto expected = case_index == 0   ? GuestGpuMissingShaderCaptureResult::kEmptySource
                          : case_index == 1 ? GuestGpuMissingShaderCaptureResult::kOversize
                                            : GuestGpuMissingShaderCaptureResult::kUnsupportedStage;
    const uint32_t stage = case_index == 2 ? 99 : 1;
    CHECK(capture.TryCapture(source, stage, 0, 7) == expected);
    GuestGpuMissingShaderSnapshot snapshot;
    REQUIRE(capture.CopySnapshot(snapshot));
    CHECK(snapshot.status == expected);
    CHECK(snapshot.source_le.empty());
    auto fatal = Missing(7, 0);
    fatal.stage = stage;
    REQUIRE(capture.ExportAfterWatchdog(true, &fatal) ==
            GuestGpuMissingShaderExportResult::kRejectedCapture);
    CHECK_FALSE(std::filesystem::exists(root.path / "capture/source.ucode"));
    CHECK(Read(root.path / "capture/receipt.json").find("\"status\":\"rejected_capture\"") !=
          std::string::npos);
  }
}

REX_TEST_CASE("Missing shader maximum source and profile capacities are inclusive",
              "[gpu][missing-shader]") {
  PrivateRoot root;
  auto config = root.Config();
  GuestGpuMissingShaderCapture capture;
  config.canonical_profile =
      "{" + std::string(GuestGpuMissingShaderCapture::kMaxProfileBytes - 3, ' ') + "}\n";
  config.profile_sha256 = rex::crypto::sha256(config.canonical_profile);
  REQUIRE(capture.Configure(config) == GuestGpuMissingShaderConfigureResult::kConfigured);
  std::vector<uint32_t> words(GuestGpuMissingShaderCapture::kMaxSourceBytes / 4, 0x12345678);
  CHECK(capture.TryCapture(words, 0, 0, 0) == GuestGpuMissingShaderCaptureResult::kCaptured);
  GuestGpuMissingShaderSnapshot snapshot;
  REQUIRE(capture.CopySnapshot(snapshot));
  CHECK(snapshot.source_le.size() == GuestGpuMissingShaderCapture::kMaxSourceBytes);
}

REX_TEST_CASE("Earlier fatal cannot be claimed by a later captured miss", "[gpu][missing-shader]") {
  PrivateRoot root;
  GuestGpuLifecycle lifecycle(true);
  auto& capture = lifecycle.missing_shader_capture();
  REQUIRE(capture.Configure(root.Config()) == GuestGpuMissingShaderConfigureResult::kConfigured);
  REQUIRE(lifecycle.ReportFatal({GuestGpuFatalReason::kHostGpuLoss, 123}));
  REQUIRE(capture.TryCapture(kWords, 1, 0, GuestHash(kWords)) ==
          GuestGpuMissingShaderCaptureResult::kCaptured);
  CHECK_FALSE(lifecycle.ReportFatal(Missing(GuestHash(kWords), 0)));
  GuestGpuFatalRecord fatal;
  REQUIRE(lifecycle.CopyFatal(fatal));
  CHECK(capture.ExportAfterWatchdog(true, &fatal) ==
        GuestGpuMissingShaderExportResult::kSuperseded);
  const auto receipt = Read(root.path / "capture/receipt.json");
  CHECK(receipt.find("\"status\":\"superseded\"") != std::string::npos);
  CHECK(receipt.find("\"fatal_matches_capture\":false") != std::string::npos);
  CHECK(receipt.find("\"detail\":123") != std::string::npos);
  CHECK(lifecycle.ExitCode() == 1);
}

REX_TEST_CASE("Wrong guest-byte hash is diagnostic not qualified source", "[gpu][missing-shader]") {
  PrivateRoot root;
  GuestGpuMissingShaderCapture capture;
  REQUIRE(capture.Configure(root.Config()) == GuestGpuMissingShaderConfigureResult::kConfigured);
  REQUIRE(capture.TryCapture(kWords, 1, 0, 0) == GuestGpuMissingShaderCaptureResult::kCaptured);
  auto fatal = Missing(0, 0);
  CHECK(capture.ExportAfterWatchdog(true, &fatal) ==
        GuestGpuMissingShaderExportResult::kSourceHashMismatch);
  CHECK(Read(root.path / "capture/receipt.json").find("\"source_hash_matches\":false") !=
        std::string::npos);
}

REX_TEST_CASE("Missing shader configuration rejects provenance and unsafe destinations",
              "[gpu][missing-shader]") {
  PrivateRoot root;
  for (unsigned i = 0; i < 6; ++i) {
    auto config = root.Config(std::to_string(i));
    GuestGpuMissingShaderCapture capture;
    if (i == 0)
      config.profile_sha256[0] = 'x';
    if (i == 1)
      config.pack_sha256 = std::string(63, '1');
    if (i == 2)
      config.media_sha256 = std::string(64, 'A');
    if (i == 3)
      config.sdk_identity = "invalid\"json";
    if (i == 4)
      config.canonical_profile += ' ';
    if (i == 5)
      config.canonical_profile.assign(GuestGpuMissingShaderCapture::kMaxProfileBytes + 1, 'x');
    CHECK(capture.Configure(config) == GuestGpuMissingShaderConfigureResult::kInvalidConfig);
    CHECK_FALSE(std::filesystem::exists(config.directory));
  }
  std::filesystem::create_directory(root.path / "existing");
  std::filesystem::create_directory_symlink(root.path, root.path / "alias");
  for (const auto& path :
       {std::string("relative"), (root.path / "existing").string(),
        (root.path / "alias/capture").string(), (root.path / "../capture").string()}) {
    GuestGpuMissingShaderCapture capture;
    auto config = root.Config();
    config.directory = path;
    CHECK(capture.Configure(config) == GuestGpuMissingShaderConfigureResult::kDirectoryFailure);
  }
  std::filesystem::create_directory(root.path / "writable");
  REQUIRE(::chmod((root.path / "writable").c_str(), 0777) == 0);
  GuestGpuMissingShaderCapture capture;
  CHECK(capture.Configure(root.Config("writable/capture")) ==
        GuestGpuMissingShaderConfigureResult::kDirectoryFailure);
}

REX_TEST_CASE("Capture export refuses existing bodies and leaves no commit receipt",
              "[gpu][missing-shader]") {
  PrivateRoot root;
  GuestGpuMissingShaderCapture capture;
  REQUIRE(capture.Configure(root.Config()) == GuestGpuMissingShaderConfigureResult::kConfigured);
  const auto outside = root.path / "outside";
  {
    std::ofstream stream(outside);
    stream << "untouched";
  }
  std::filesystem::create_symlink(outside, root.path / "capture/source.ucode");
  REQUIRE(capture.TryCapture(kWords, 1, 0, GuestHash(kWords)) ==
          GuestGpuMissingShaderCaptureResult::kCaptured);
  auto fatal = Missing(GuestHash(kWords), 0);
  CHECK(capture.ExportAfterWatchdog(true, &fatal) == GuestGpuMissingShaderExportResult::kIoFailure);
  CHECK(Read(outside) == "untouched");
  CHECK_FALSE(std::filesystem::exists(root.path / "capture/receipt.json"));
  CHECK(std::filesystem::exists(root.path / "capture/profile.json"));
}

REX_TEST_CASE("Concurrent miss writers publish one internally consistent owned snapshot",
              "[gpu][missing-shader]") {
  PrivateRoot root;
  GuestGpuMissingShaderCapture capture;
  REQUIRE(capture.Configure(root.Config()) == GuestGpuMissingShaderConfigureResult::kConfigured);
  std::atomic<unsigned> winners{0};
  std::array<std::thread, 8> workers;
  for (unsigned i = 0; i < workers.size(); ++i)
    workers[i] = std::thread([&, i] {
      const std::array<uint32_t, 2> words{i, i};
      if (capture.TryCapture(words, i % 2, i, i) == GuestGpuMissingShaderCaptureResult::kCaptured)
        ++winners;
    });
  for (auto& worker : workers)
    worker.join();
  CHECK(winners == 1);
  GuestGpuMissingShaderSnapshot snapshot;
  REQUIRE(capture.CopySnapshot(snapshot));
  CHECK(snapshot.source_le[0] == snapshot.modification);
  CHECK(snapshot.source_le[4] == snapshot.modification);
  CHECK(snapshot.guest_be_xxh3_64 == snapshot.modification);
  CHECK(snapshot.stage == snapshot.modification % 2);
}
#endif

#endif  // REX_PLATFORM_LINUX
