/**
 * @file        gpu/xenos/draw_census.cpp
 * @brief       Bounded frame sequence draw census (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "gpu/xenos/draw_census.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <new>

#include <rex/logging/log_category.h>
#include <rex/platform.h>
#include <rex/platform/perf.h>
#include <rex/version.h>

#if REX_PLATFORM_WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace rex::gpu::draw_census {
namespace {

std::atomic<u32> g_requests_pending{0};
std::atomic<u32> g_requested{0};
std::atomic<u32> g_started{0};
std::atomic<u32> g_completed{0};
std::atomic<u32> g_dropped{0};
std::atomic<u32> g_truncated{0};
std::mutex g_last_path_mutex;
std::string g_last_path = "-";

u32 ProcessId() {
#if REX_PLATFORM_WIN32
  return static_cast<u32>(_getpid());
#else
  return static_cast<u32>(getpid());
#endif
}

void SetLastPath(const std::filesystem::path& path) {
  std::lock_guard<std::mutex> lock(g_last_path_mutex);
  g_last_path = path.string();
}

}  // namespace

void RequestCapture() {
  g_requested.fetch_add(1, std::memory_order_relaxed);
  g_requests_pending.fetch_add(1, std::memory_order_release);
}

void LogStatus() {
  std::string last_path;
  {
    std::lock_guard<std::mutex> lock(g_last_path_mutex);
    last_path = g_last_path;
  }
  REXGPU_INFO(
      "draw-census: requested={} started={} completed={} dropped={} truncated={} last_path={}",
      g_requested.load(std::memory_order_relaxed), g_started.load(std::memory_order_relaxed),
      g_completed.load(std::memory_order_relaxed), g_dropped.load(std::memory_order_relaxed),
      g_truncated.load(std::memory_order_relaxed), last_path);
}

bool HasPendingRequest() {
  return g_requests_pending.load(std::memory_order_acquire) != 0;
}

bool Recorder::Append(const void* data, size_t size, bool reserve_trailer) {
  const size_t trailer_reserve = reserve_trailer ? sizeof(TrailerRecord) : 0;
  if (size > max_buffer_bytes_ || buffer_.size() > max_buffer_bytes_ - size ||
      buffer_.size() + size > max_buffer_bytes_ - trailer_reserve) {
    MarkTruncated();
    return false;
  }
  const size_t offset = buffer_.size();
  buffer_.resize(offset + size);
  std::memcpy(buffer_.data() + offset, data, size);
  return true;
}

void Recorder::MarkTruncated() {
  if (!capture_truncated_) {
    capture_truncated_ = true;
    g_truncated.fetch_add(1, std::memory_order_relaxed);
  }
}

bool Recorder::Start(const CaptureConfig& config, u32 title_id, u64 guest_swap_ordinal,
                     u64 guest_vblank_counter, u64 vk_frame_current, u64 vk_submission,
                     u32 mode_flags) {
  capacity_draws_ = static_cast<u32>(std::max(config.capacity_draws, 1));
  max_buffer_bytes_ =
      sizeof(HeaderRecord) + size_t(capacity_draws_) * sizeof(DrawRecord) + size_t(1) * 1024 * 1024;

  buffer_.clear();
  shaders_seen_.clear();
  try {
    buffer_.reserve(max_buffer_bytes_);
    shaders_seen_.reserve(256);
  } catch (const std::bad_alloc&) {
    buffer_.clear();
    shaders_seen_.clear();
    g_dropped.fetch_add(1, std::memory_order_relaxed);
    REXGPU_ERROR("draw-census: unable to allocate {} bytes for capture", max_buffer_bytes_);
    return false;
  }

  capture_truncated_ = false;
  event_ordinal_ = 0;
  draws_recorded_ = 0;
  draws_skipped_ = 0;
  copies_ = 0;
  shaders_ = 0;
  overflow_vertex_ = 0;
  overflow_texture_ = 0;
  overflow_sampler_ = 0;
  guest_swap_ordinal_open_ = guest_swap_ordinal;

  std::filesystem::path directory = config.directory;
  if (directory.empty()) {
    directory = std::filesystem::path(platform::GetCSVLogPath()).parent_path();
  }
  char file_name[64];
  std::snprintf(file_name, sizeof(file_name), "census_%08x_%08llu.dcen", title_id,
                static_cast<unsigned long long>(guest_swap_ordinal));
  output_path_ = directory / file_name;

  HeaderRecord header{};
  header.prefix = {kRecordHeader, static_cast<u16>(sizeof(HeaderRecord)), 0};
  std::memcpy(header.magic, "THP8DCEN", sizeof(header.magic));
  header.schema_version = kSchemaVersion;
  header.header_size = sizeof(HeaderRecord);
  std::snprintf(header.sdk_version, sizeof(header.sdk_version), "%s", REXGLUE_VERSION_STRING);
  std::snprintf(header.census_tag, sizeof(header.census_tag), "%s", config.tag.c_str());
  header.title_id = title_id;
  header.pid = ProcessId();
  header.unix_time_ns = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                             std::chrono::system_clock::now().time_since_epoch())
                                             .count());
  header.guest_swap_ordinal = guest_swap_ordinal;
  header.vk_frame_current = vk_frame_current;
  header.vk_submission = vk_submission;
  header.mode_flags = mode_flags;
  header.capacity_draws = capacity_draws_;
  header.draw_record_size = sizeof(DrawRecord);
  header.shader_record_size = sizeof(ShaderRecord);
  header.copy_record_size = sizeof(CopyRecord);
  header.trailer_size = sizeof(TrailerRecord);
  // reserved[0..1]: the opening CommandProcessor counter, which counts vblanks too.
  header.reserved[0] = static_cast<u32>(guest_vblank_counter);
  header.reserved[1] = static_cast<u32>(guest_vblank_counter >> 32);

  recording_ = true;
  if (!Append(&header, sizeof(header))) {
    recording_ = false;
    g_dropped.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  g_started.fetch_add(1, std::memory_order_relaxed);
  return true;
}

void Recorder::Complete(u64 guest_swap_ordinal_close, i64 draw_calls_snapshot,
                        bool release_storage) {
  const u32 completed = g_completed.fetch_add(1, std::memory_order_relaxed) + 1;

  TrailerRecord trailer{};
  trailer.prefix = {kRecordTrailer, static_cast<u16>(sizeof(TrailerRecord)), event_ordinal_};
  trailer.draws_recorded = draws_recorded_;
  trailer.draws_skipped = draws_skipped_;
  trailer.copies = copies_;
  trailer.shaders = shaders_;
  trailer.requested = g_requested.load(std::memory_order_relaxed);
  trailer.started = g_started.load(std::memory_order_relaxed);
  trailer.completed = completed;
  trailer.dropped = g_dropped.load(std::memory_order_relaxed);
  trailer.truncated = g_truncated.load(std::memory_order_relaxed);
  trailer.overflow_vertex = overflow_vertex_;
  trailer.overflow_texture = overflow_texture_;
  trailer.overflow_sampler = overflow_sampler_;
  trailer.draw_calls_snapshot = draw_calls_snapshot;
  trailer.bytes_written = buffer_.size() + sizeof(TrailerRecord);
  trailer.guest_swap_ordinal_close = guest_swap_ordinal_close;
  Append(&trailer, sizeof(trailer), false);

  std::error_code directory_error;
  if (!output_path_.parent_path().empty()) {
    std::filesystem::create_directories(output_path_.parent_path(), directory_error);
  }
  bool wrote_file = false;
  if (!directory_error) {
    if (std::FILE* file = std::fopen(output_path_.string().c_str(), "wb")) {
      wrote_file = std::fwrite(buffer_.data(), 1, buffer_.size(), file) == buffer_.size();
      wrote_file = std::fclose(file) == 0 && wrote_file;
    }
  }
  SetLastPath(output_path_);
  if (!wrote_file) {
    REXGPU_ERROR("draw-census: failed to write {}", output_path_.string());
  }

  REXGPU_INFO(
      "draw-census: completed swap={} draws={} skipped={} copies={} shaders={} bytes={} "
      "truncated={} path={}",
      guest_swap_ordinal_open_, draws_recorded_, draws_skipped_, copies_, shaders_, buffer_.size(),
      capture_truncated_ ? 1 : 0, output_path_.string());

  recording_ = false;
  capture_truncated_ = false;
  buffer_.clear();
  shaders_seen_.clear();
  if (release_storage) {
    buffer_.shrink_to_fit();
    shaders_seen_.shrink_to_fit();
  }
}

bool Recorder::OnSwap(const CaptureConfig& config, u32 title_id, u64 guest_swap_ordinal,
                      u64 guest_vblank_counter, u64 vk_frame_current, u64 vk_submission,
                      u32 mode_flags, i64 draw_calls_snapshot) {
  if (recording_) {
    // Requests made while a capture frame is open are not queued behind its latched sequence.
    const u32 requests_during_capture = g_requests_pending.exchange(0, std::memory_order_acq_rel);
    if (requests_during_capture) {
      g_dropped.fetch_add(requests_during_capture, std::memory_order_relaxed);
    }
    const bool continue_sequence = sequence_frames_remaining_ != 0;
    Complete(guest_swap_ordinal, draw_calls_snapshot, !continue_sequence);
    if (continue_sequence) {
      if (Start(config, title_id, guest_swap_ordinal, guest_vblank_counter, vk_frame_current,
                vk_submission, mode_flags)) {
        --sequence_frames_remaining_;
        return true;
      }
      sequence_frames_remaining_ = 0;
    }
    return false;
  }

  const u32 requests = g_requests_pending.exchange(0, std::memory_order_acq_rel);
  if (!requests) {
    return false;
  }
  if (requests > 1) {
    g_dropped.fetch_add(requests - 1, std::memory_order_relaxed);
  }
  sequence_frames_remaining_ = static_cast<u32>(std::clamp(config.sequence_frames, 1, 8));
  if (Start(config, title_id, guest_swap_ordinal, guest_vblank_counter, vk_frame_current,
            vk_submission, mode_flags)) {
    --sequence_frames_remaining_;
    return true;
  }
  sequence_frames_remaining_ = 0;
  return false;
}

bool Recorder::RecordShader(ShaderRecord record) {
  if (!IsRecording()) {
    return false;
  }
  const std::pair<u64, u8> identity{record.ucode_hash, record.shader_type};
  if (std::find(shaders_seen_.begin(), shaders_seen_.end(), identity) != shaders_seen_.end()) {
    return true;
  }
  record.prefix = {kRecordShader, static_cast<u16>(sizeof(ShaderRecord)), event_ordinal_};
  if (!Append(&record, sizeof(record))) {
    return false;
  }
  shaders_seen_.push_back(identity);
  ++shaders_;
  return true;
}

bool Recorder::RecordDraw(DrawRecord record) {
  if (!IsRecording()) {
    return false;
  }
  if (draws_recorded_ >= capacity_draws_) {
    MarkTruncated();
    return false;
  }
  record.prefix = {kRecordDraw, static_cast<u16>(sizeof(DrawRecord)), event_ordinal_};
  record.draw_ordinal = draws_recorded_;
  if (!Append(&record, sizeof(record))) {
    return false;
  }
  if (record.flags & kDrawVertexBindingOverflow) {
    ++overflow_vertex_;
  }
  if (record.flags & kDrawTextureOverflow) {
    ++overflow_texture_;
  }
  if (record.flags & kDrawSamplerOverflow) {
    ++overflow_sampler_;
  }
  ++draws_recorded_;
  ++event_ordinal_;
  return true;
}

bool Recorder::RecordCopy(CopyRecord record) {
  if (!IsRecording()) {
    return false;
  }
  record.prefix = {kRecordCopy, static_cast<u16>(sizeof(CopyRecord)), event_ordinal_};
  record.draws_before = draws_recorded_;
  if (!Append(&record, sizeof(record))) {
    return false;
  }
  ++copies_;
  ++event_ordinal_;
  return true;
}

void Recorder::NoteDrawSkipped() {
  if (IsRecording()) {
    ++draws_skipped_;
  }
}

}  // namespace rex::gpu::draw_census
