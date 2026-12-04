/**
 * @file        tests/unit/gpu/draw_census_test.cpp
 * @brief       Draw census capture file layout (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "rex_test.h"

#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "gpu/xenos/draw_census.h"

namespace census = rex::gpu::draw_census;

namespace {

struct ScratchDirectory {
  std::filesystem::path path;
  ScratchDirectory() {
    path = std::filesystem::temp_directory_path() /
           ("rex-draw-census-test-" +
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(path);
  }
  ~ScratchDirectory() {
    std::error_code error;
    std::filesystem::remove_all(path, error);
  }
};

std::vector<char> ReadAll(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

}  // namespace

REX_TEST_CASE("draw census writes one capture per requested frame", "[gpu][thp8]") {
  ScratchDirectory scratch;
  census::CaptureConfig config;
  config.directory = scratch.path;
  config.tag = "unit";
  config.capacity_draws = 4;
  config.sequence_frames = 1;

  census::Recorder recorder;
  CHECK_FALSE(recorder.OnSwap(config, 0x4156089C, 1, 1, 1, 1, 0, 0));
  CHECK_FALSE(recorder.IsRecording());

  census::RequestCapture();
  CHECK(census::HasPendingRequest());
  REQUIRE(recorder.OnSwap(config, 0x4156089C, 2, 2, 2, 2, census::kModeNativeFrame, 0));
  CHECK_FALSE(census::HasPendingRequest());
  REQUIRE(recorder.IsRecording());

  census::ShaderRecord shader{};
  shader.ucode_hash = 0x1234;
  CHECK(recorder.RecordShader(shader));
  CHECK(recorder.RecordShader(shader));  // a repeated shader is written once
  census::DrawRecord draw{};
  draw.flags = census::kDrawIndexed;
  CHECK(recorder.RecordDraw(draw));
  census::CopyRecord copy{};
  CHECK(recorder.RecordCopy(copy));
  recorder.NoteDrawSkipped();

  CHECK_FALSE(recorder.OnSwap(config, 0x4156089C, 3, 3, 3, 3, 0, 7));
  CHECK_FALSE(recorder.HasOpenCapture());

  const auto file = scratch.path / "census_4156089c_00000002.dcen";
  REQUIRE(std::filesystem::exists(file));
  const std::vector<char> bytes = ReadAll(file);
  REQUIRE(bytes.size() == sizeof(census::HeaderRecord) + sizeof(census::ShaderRecord) +
                              sizeof(census::DrawRecord) + sizeof(census::CopyRecord) +
                              sizeof(census::TrailerRecord));
  census::HeaderRecord header;
  std::memcpy(&header, bytes.data(), sizeof(header));
  CHECK(std::memcmp(header.magic, "THP8DCEN", 8) == 0);
  CHECK(header.schema_version == census::kSchemaVersion);
  CHECK(header.title_id == 0x4156089C);
  CHECK(header.mode_flags == census::kModeNativeFrame);
  CHECK(std::string(header.census_tag) == "unit");

  census::TrailerRecord trailer;
  std::memcpy(&trailer, bytes.data() + bytes.size() - sizeof(trailer), sizeof(trailer));
  CHECK(trailer.draws_recorded == 1);
  CHECK(trailer.draws_skipped == 1);
  CHECK(trailer.copies == 1);
  CHECK(trailer.shaders == 1);
  CHECK(trailer.draw_calls_snapshot == 7);
  CHECK(trailer.guest_swap_ordinal_close == 3);
}

REX_TEST_CASE("draw census truncates at its draw capacity", "[gpu][thp8]") {
  ScratchDirectory scratch;
  census::CaptureConfig config;
  config.directory = scratch.path;
  config.capacity_draws = 1;
  config.sequence_frames = 2;

  census::Recorder recorder;
  census::RequestCapture();
  REQUIRE(recorder.OnSwap(config, 1, 10, 0, 0, 0, 0, 0));
  census::DrawRecord draw{};
  CHECK(recorder.RecordDraw(draw));
  CHECK_FALSE(recorder.RecordDraw(draw));
  CHECK_FALSE(recorder.IsRecording());
  CHECK(recorder.HasOpenCapture());
  // The second frame of the sequence opens at the next swap, the third closes it.
  CHECK(recorder.OnSwap(config, 1, 11, 0, 0, 0, 0, 0));
  CHECK_FALSE(recorder.OnSwap(config, 1, 12, 0, 0, 0, 0, 0));
  CHECK(std::filesystem::exists(scratch.path / "census_00000001_00000010.dcen"));
  CHECK(std::filesystem::exists(scratch.path / "census_00000001_00000011.dcen"));
  census::LogStatus();
}
