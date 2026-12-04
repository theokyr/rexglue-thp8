/**
 * @file        gpu/xenos/native_telemetry.cpp
 * @brief       Native residency diagnostic bookkeeping (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "gpu/xenos/native_telemetry.h"

#include <algorithm>
#include <bit>
#include <optional>
#include <string_view>
#include <unordered_set>
#include <vector>

#include <rex/chrono.h>
#include <rex/logging/log_category.h>
#include <rex/platform/perf.h>

namespace rex::gpu::native_telemetry {

namespace {

// The ranges index the 512 MB shared memory buffer, at the 4 KB host page granularity.
constexpr u32 kBufferSize = 512u * 1024u * 1024u;
constexpr u32 kPageSizeLog2 = 12;
constexpr u32 kPageCount = kBufferSize >> kPageSizeLog2;
constexpr size_t kPageWords = kPageCount / 64;

struct State {
  // Per frame: the distinct (start, length) vertex ranges, and the pages they and the frame's
  // texture requests cover.
  std::unordered_set<u64> vertex_ranges;
  std::vector<u64> vertex_pages = std::vector<u64>(kPageWords, 0);
  std::vector<u64> texture_pages = std::vector<u64>(kPageWords, 0);
  i64 unique_vertex_bytes = 0;

  // Session lifetime: every distinct resolve destination, and how many landed on a page some
  // vertex fetch also read.
  std::unordered_set<u64> resolve_ranges;
  std::vector<u64> vertex_pages_session = std::vector<u64>(kPageWords, 0);
  u64 resolve_vertex_overlaps = 0;

  // About 1 Hz summary accumulation.
  u64 log_tick = 0;
  u64 frames = 0;
  i64 native_draws = 0;
  i64 fallback_draws = 0;
  i64 native_seq_evictions = 0;
  i64 make_range_valid_calls = 0;
  i64 watch_rearms = 0;
  i64 request_range_vertex_bytes = 0;
  i64 request_range_texture_bytes = 0;
  i64 unique_vertex_bytes_sum = 0;
  i64 index_bytes = 0;
  i64 shared_page_overlaps = 0;
  i64 drain_us_sum = 0;
  i64 drain_us_max = 0;
  u64 drain_samples = 0;
};

State& GetState() {
  static State s;
  return s;
}

// False when the range is empty or outside the shared memory buffer.
bool ClampRange(u32& start, u32& length) {
  if (!length || start >= kBufferSize) {
    return false;
  }
  length = std::min(length, kBufferSize - start);
  return true;
}

void MarkPages(std::vector<u64>& pages, u32 start, u32 length) {
  u32 page_first = start >> kPageSizeLog2;
  u32 page_last = (start + length - 1) >> kPageSizeLog2;
  for (u32 page = page_first; page <= page_last; ++page) {
    pages[page >> 6] |= u64(1) << (page & 63);
  }
}

bool AnyPageSet(const std::vector<u64>& pages, u32 start, u32 length) {
  u32 page_first = start >> kPageSizeLog2;
  u32 page_last = (start + length - 1) >> kPageSizeLog2;
  for (u32 page = page_first; page <= page_last; ++page) {
    if (pages[page >> 6] & (u64(1) << (page & 63))) {
      return true;
    }
  }
  return false;
}

constexpr u64 RangeKey(u32 start, u32 length) {
  return u64(start) | (u64(length) << 32);
}

i64 Snapshot(std::string_view name) {
  std::optional<platform::CounterID> id = platform::FindCounter(name);
  return id ? platform::GetSnapshotCounter(*id) : 0;
}

}  // namespace

void NoteVertexRange(u32 start, u32 length) {
  if (!ClampRange(start, length)) {
    return;
  }
  State& s = GetState();
  if (!s.vertex_ranges.insert(RangeKey(start, length)).second) {
    return;
  }
  s.unique_vertex_bytes += length;
  MarkPages(s.vertex_pages, start, length);
  MarkPages(s.vertex_pages_session, start, length);
}

void NoteIndexRange(u32 start, u32 length) {
  if (!ClampRange(start, length)) {
    return;
  }
  // Index data shares the vertex page set: an index buffer on a watched texture page is the same
  // blind spot as a vertex buffer there.
  State& s = GetState();
  MarkPages(s.vertex_pages, start, length);
  MarkPages(s.vertex_pages_session, start, length);
}

void NoteTextureRange(u32 start, u32 length) {
  if (!ClampRange(start, length)) {
    return;
  }
  MarkPages(GetState().texture_pages, start, length);
}

void NoteResolveDestination(u32 start, u32 length) {
  if (!ClampRange(start, length)) {
    return;
  }
  State& s = GetState();
  if (!s.resolve_ranges.insert(RangeKey(start, length)).second) {
    return;
  }
  bool hits_vertex_data = AnyPageSet(s.vertex_pages_session, start, length);
  if (hits_vertex_data) {
    ++s.resolve_vertex_overlaps;
  }
  REXGPU_INFO(
      "gpu_native_stats: resolve destination 0x{:08X} + 0x{:X} bytes ({} unique so far, "
      "vertex-range overlap: {})",
      start, length, s.resolve_ranges.size(), hits_vertex_data ? "YES" : "no");
}

void EndFrame(i64 cp_drain_us) {
  State& s = GetState();

  u32 overlap_pages = 0;
  for (size_t i = 0; i < kPageWords; ++i) {
    overlap_pages += static_cast<u32>(std::popcount(s.vertex_pages[i] & s.texture_pages[i]));
  }

  REX_PERF_SET("native_unique_vertex_bytes", s.unique_vertex_bytes);
  REX_PERF_SET("shared_page_overlaps", static_cast<i64>(overlap_pages));

  s.vertex_ranges.clear();
  std::fill(s.vertex_pages.begin(), s.vertex_pages.end(), u64(0));
  std::fill(s.texture_pages.begin(), s.texture_pages.end(), u64(0));
  i64 unique_vertex_bytes = s.unique_vertex_bytes;
  s.unique_vertex_bytes = 0;

  // The frame's accumulators were snapshotted at the top of the swap packet, so the snapshot is
  // exactly the frame that just ended. The two values set above landed after that snapshot and
  // are carried in locally.
  ++s.frames;
  s.native_draws += Snapshot("native_draws");
  s.fallback_draws += Snapshot("native_fallback_draws");
  s.native_seq_evictions += Snapshot("native_seq_evictions");
  s.make_range_valid_calls += Snapshot("make_range_valid_calls");
  s.watch_rearms += Snapshot("watch_rearms");
  s.request_range_vertex_bytes += Snapshot("request_range_vertex_bytes");
  s.request_range_texture_bytes += Snapshot("request_range_texture_bytes");
  s.index_bytes += Snapshot("native_index_bytes");
  s.unique_vertex_bytes_sum += unique_vertex_bytes;
  s.shared_page_overlaps += static_cast<i64>(overlap_pages);
  if (cp_drain_us >= 0) {
    s.drain_us_sum += cp_drain_us;
    s.drain_us_max = std::max(s.drain_us_max, cp_drain_us);
    ++s.drain_samples;
  }

  u64 now = Clock::GetHostTickCount();
  u64 frequency = Clock::GetHostTickFrequency();
  if (!s.log_tick) {
    s.log_tick = now;
    return;
  }
  if (now - s.log_tick < frequency) {
    return;
  }
  s.log_tick = now;

  // Per frame averages for a reader, then the raw window totals as key=value for tools.
  double frames = static_cast<double>(s.frames);
  REXGPU_INFO(
      "gpu_native_stats: {} frames | native draws {:.0f} (fallback {:.0f}) | seq evictions "
      "{:.1f} | drain avg {:.2f} ms max {:.2f} ms | MakeRangeValid {:.0f} | watch rearms {:.0f} | "
      "RequestRange KiB vtx {:.0f} tex {:.0f} | unique vtx KiB {:.0f} | index KiB {:.0f} | shared "
      "pages {:.1f} | resolve dests {} (vtx overlaps {}) | frames={} native_draws={} "
      "native_fallback_draws={} native_seq_evictions={} make_range_valid_calls={} watch_rearms={} "
      "request_range_vertex_bytes={} request_range_texture_bytes={} native_unique_vertex_bytes={} "
      "native_index_bytes={} shared_page_overlaps={} cp_drain_us_sum={} cp_drain_us_max={} "
      "cp_drain_samples={} resolve_dests={} resolve_vertex_overlaps={}",
      s.frames, double(s.native_draws) / frames, double(s.fallback_draws) / frames,
      double(s.native_seq_evictions) / frames,
      s.drain_samples ? double(s.drain_us_sum) / double(s.drain_samples) / 1000.0 : 0.0,
      double(s.drain_us_max) / 1000.0, double(s.make_range_valid_calls) / frames,
      double(s.watch_rearms) / frames, double(s.request_range_vertex_bytes) / frames / 1024.0,
      double(s.request_range_texture_bytes) / frames / 1024.0,
      double(s.unique_vertex_bytes_sum) / frames / 1024.0, double(s.index_bytes) / frames / 1024.0,
      double(s.shared_page_overlaps) / frames, s.resolve_ranges.size(), s.resolve_vertex_overlaps,
      s.frames, s.native_draws, s.fallback_draws, s.native_seq_evictions, s.make_range_valid_calls,
      s.watch_rearms, s.request_range_vertex_bytes, s.request_range_texture_bytes,
      s.unique_vertex_bytes_sum, s.index_bytes, s.shared_page_overlaps, s.drain_us_sum,
      s.drain_us_max, s.drain_samples, s.resolve_ranges.size(), s.resolve_vertex_overlaps);

  s.frames = 0;
  s.native_draws = 0;
  s.fallback_draws = 0;
  s.native_seq_evictions = 0;
  s.make_range_valid_calls = 0;
  s.watch_rearms = 0;
  s.request_range_vertex_bytes = 0;
  s.request_range_texture_bytes = 0;
  s.unique_vertex_bytes_sum = 0;
  s.index_bytes = 0;
  s.shared_page_overlaps = 0;
  s.drain_us_sum = 0;
  s.drain_us_max = 0;
  s.drain_samples = 0;
}

}  // namespace rex::gpu::native_telemetry
