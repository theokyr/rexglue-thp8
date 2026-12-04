/**
 * @file        gpu/xenos/vulkan/native_residency.cpp
 * @brief       Native residency draw path policy (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "gpu/xenos/vulkan/native_residency.h"

#include <algorithm>
#include <cstring>
#include <iterator>

#include <xxhash.h>

#include <rex/assert.h>
#include <rex/chrono.h>
#include <rex/platform/thread.h>
#include <rex/logging/log_category.h>
#include <rex/platform/perf.h>

#include "gpu/xenos/cp_phase_timers.h"
#include "gpu/xenos/physical_memory.h"
#include "gpu/xenos/vulkan/command_processor.h"
#include "gpu/xenos/vulkan/primitive_processor.h"

namespace rex::gpu::vulkan {

namespace {

const u8* GuestBytes(IPhysicalMemory& memory, u32 start, u32 length) {
  return GetPhysicalForRead<u8>(memory, start, length);
}

}  // namespace

NativeResidency::NativeResidency(XenosSettings& settings)
    : settings_(settings), resolve_pages_(kResolvePageWords, 0) {
  // About 2300 distinct vertex ranges per frame in the busy fixture; keep the node table sparse,
  // its default load factor showed in the busy window profile.
  range_table_.max_load_factor(0.5f);
  range_table_.reserve(kExpectedFrameRangeCount);
  current_frame_ranges_.reserve(kExpectedFrameRangeCount);
  prefetch_ranges_.reserve(kExpectedFrameRangeCount);
}

NativeResidency::~NativeResidency() {
  JoinEarlyPrefetchHash();
  DiscardAsyncPrefetch();
  speculative_stop_.store(true, std::memory_order_release);
  speculative_active_.store(true, std::memory_order_release);
  if (speculative_thread_.joinable()) {
    speculative_thread_.join();
  }
  {
    std::lock_guard<std::mutex> lock(prefetch_hash_mutex_);
    prefetch_hash_stop_ = true;
  }
  prefetch_hash_cv_.notify_one();
  if (prefetch_hash_thread_.joinable()) {
    prefetch_hash_thread_.join();
  }
}

void NativeResidency::LatchFrameModeAtSwap() {
  // THP8 (341ee2c5): before anything is re-latched; StartAsyncPrefetchHashes follows and asserts
  // nothing else is in flight on the helper.
  JoinEarlyPrefetchHash();

  // Judge the frame that ended before resetting it. Frames that mostly could not be served
  // natively pay the fingerprinting for nothing; three in a row clear the master setting, and
  // setting it again re-arms.
  u64 candidate_draws = frame_native_draws_ + frame_fallback_draws_;
  if (native_frame_ && candidate_draws >= kLatchMinCandidateDraws) {
    if (frame_fallback_draws_ * 2 > candidate_draws) {
      if (++latch_streak_ >= kLatchFrameCount) {
        latch_streak_ = 0;
        if (auto cleared = settings_.native_residency.Set(false); !cleared) {
          REXGPU_WARN("Native residency: could not clear gpu.xenos.native_residency: {}",
                      cleared.error().message);
        }
        REXGPU_WARN(
            "Native residency disabled: {} consecutive frames fell back to the emulated path for "
            "more than half of their draws (last frame {} of {}). Re-enable it to try again.",
            kLatchFrameCount, frame_fallback_draws_, candidate_draws);
      }
    } else {
      latch_streak_ = 0;
    }
  }
  frame_native_draws_ = 0;
  frame_fallback_draws_ = 0;

  ++frame_epoch_;
  bool native_frame_previous = native_frame_;
  native_frame_ = settings_.native_residency.Get();
  native_index_frame_ = native_frame_ && settings_.native_index.Get();
  native_vertex_frame_ = native_frame_ && settings_.native_vertex.Get();
  dedup_frame_ = settings_.native_dedup.Get();
  // Only in a native frame: the emulated path never changes shape for a diagnostic.
  verify_frame_ = native_frame_ && settings_.native_verify.Get();
  // Prefetch stays out of both diagnostic modes.
  prefetch_frame_ = native_vertex_frame_ && dedup_frame_ && !verify_frame_ &&
                    settings_.native_prefetch.Get();
  prefetch_reuse_frame_ = prefetch_frame_ && settings_.native_prefetch_reuse.Get();
  prefetch_deferred_revalidate_frame_ =
      prefetch_reuse_frame_ && settings_.native_prefetch_deferred_revalidate.Get();
  // THP8 (87ce92be): gpu.xenos.native_prefetch_hash_async.
  prefetch_hash_async_frame_ = prefetch_frame_ && !prefetch_deferred_revalidate_frame_ &&
                               settings_.native_prefetch_hash_async.Get();
  // THP8 (bf616871): rides the prefetch preconditions and stays out of oracle frames.
  validate_speculative_frame_ =
      prefetch_frame_ && !verify_frame_ && settings_.native_validate_speculative.Get();
  // THP8 (341ee2c5, a5d4151d): both forms ride the stack that posts a swap time job. The wave
  // stays out of deferred revalidation, which reuses the previous fingerprint instead of taking
  // one; the cost probe is subsumed by the wave, which would otherwise hash the prefix twice.
  early_wave_frame_ = prefetch_hash_async_frame_ && !prefetch_deferred_revalidate_frame_ &&
                      settings_.native_prefetch_hash_early.Get();
  early_cost_frame_ = prefetch_hash_async_frame_ && !early_wave_frame_ &&
                      settings_.native_prefetch_hash_early_cost.Get();
  early_cost_draw_threshold_ = settings_.native_prefetch_hash_early_draw.Get();
  early_cost_draws_ = 0;
  early_cost_posted_ = false;
  range_head_prefetch_frame_ = native_vertex_frame_ && settings_.native_range_head_prefetch.Get();
  phase_timers_frame_ = settings_.cp_phase_timers.Get();
  hash_max_bytes_frame_ = settings_.native_hash_max_bytes.Get();
  hash_min_bytes_frame_ = verify_frame_ ? 0 : settings_.native_hash_min_bytes.Get();
  draw_index_residency_allowed_ = false;
  draw_vertex_residency_allowed_ = false;

  if (native_frame_ && !native_frame_previous) {
    // Switching on: nothing learned while the emulated path owned the buffer is trusted.
    range_table_.clear();
    ++range_table_generation_;
    latch_streak_ = 0;
  } else if (native_frame_ && !(frame_epoch_ & (kEntrySweepPeriodFrames - 1))) {
    bool erased_entry = false;
    for (auto it = range_table_.begin(); it != range_table_.end();) {
      // A range recorded in the frame that just ended owns an Entry* carried into the prefetch
      // wave; PrefetchFrame stamps it right after.
      bool recorded_for_prefetch = it->second.prefetch_record_epoch + 1 == frame_epoch_;
      if (!recorded_for_prefetch && frame_epoch_ - it->second.last_epoch > kEntryMaxAgeFrames) {
        it = range_table_.erase(it);
        erased_entry = true;
      } else {
        it = std::next(it);
      }
    }
    if (erased_entry) {
      ++range_table_generation_;
    }
  }

  if (prefetch_frame_) {
    // Swap rather than move, keeping both allocations across frames.
    prefetch_ranges_.swap(current_frame_ranges_);
    current_frame_ranges_.clear();
  } else {
    current_frame_ranges_.clear();
    prefetch_ranges_.clear();
  }
}

void NativeResidency::PreparePrefetchHashes() {
  // THP8 (a5d4151d): an early wave belongs to the ranges of the frame that just ended, which the
  // latch moved into prefetch_ranges_ right after joining it; the epoch makes it single use.
  const bool adopt = early_wave_adoptable_ && early_wave_epoch_ + 1 == frame_epoch_;
  early_wave_adoptable_ = false;

  for (size_t index = 0; index < prefetch_ranges_.size(); ++index) {
    VertexRange& range = prefetch_ranges_[index];
    range.hash_eligible = false;
    range.hash_ready = false;
    range.accepted = false;
    range.uploaded = false;
    if (!range.length || range.start >= SharedMemory::kBufferSize ||
        SharedMemory::kBufferSize - range.start < range.length ||
        range.length > hash_max_bytes_frame_ ||
        IntersectsResolveDestination(range.start, range.length)) {
      continue;
    }
    Entry& entry = *range.entry;
    if (entry.blacklisted) {
      continue;
    }
    // THP8 (cc588f3f): keep the prior snapshot until the first consumer validates it once. Only
    // safe with the exact sequence adoption in RequestVertexRange.
    if (prefetch_deferred_revalidate_frame_ && entry.hash_valid) {
      range.hash = entry.hash;
      range.hash_ready = true;
      continue;
    }
    // THP8 (a5d4151d): adopt the wave's fingerprint for the prefix it covered, identity confirmed
    // against the copied range; ready but not eligible, so only the hash is saved and the
    // ordinary reuse-or-upload decision still runs. The checks above ran again first, since a
    // resolve destination may have appeared after the wave was posted.
    if (adopt && index < early_wave_.size() && early_wave_[index].hashed &&
        early_wave_[index].start == range.start && early_wave_[index].length == range.length) {
      range.hash = early_wave_[index].hash;
      range.hash_ready = true;
      REX_PERF_DEFERRED_INC("native_prefetch_early_adopted");
      continue;
    }
    range.hash_eligible = true;
  }
}

void NativeResidency::HashPreparedPrefetchRanges(IPhysicalMemory& memory, bool offthread) {
  const bool phase_timers_enabled = phase_timers_frame_ && !offthread;
  [[maybe_unused]] u64 offthread_bytes = 0;
  const u64 job_tick = offthread ? Clock::GetHostTickCount() : 0;
  for (VertexRange& range : prefetch_ranges_) {
    if (!range.hash_eligible) {
      continue;
    }
    const u8* source = GuestBytes(memory, range.start, range.length);
    if (!source) {
      range.hash_eligible = false;
      continue;
    }
    if (!offthread) {
      REX_PERF_DEFERRED_ADD("native_bytes_hashed", range.length);
    }
    const u64 hash_tick = phase_timers_enabled ? Clock::GetHostTickCount() : 0;
    const u64 hash = XXH3_64bits(source, range.length);
    if (phase_timers_enabled) {
      cp_phase_timers::Add(cp_phase_timers::Phase::kPrefetchHash,
                           Clock::GetHostTickCount() - hash_tick);
    }
    range.hash = hash;
    range.hash_ready = true;
    offthread_bytes += range.length;
  }

  if (offthread) {
    // The helper thread owns no deferred counter batch, so these are atomic adds, one per job.
    [[maybe_unused]] const u64 ticks = Clock::GetHostTickCount() - job_tick;
    [[maybe_unused]] const u64 frequency = Clock::GetHostTickFrequency();
    REX_PERF_ADD("native_bytes_hashed", static_cast<i64>(offthread_bytes));
    REX_PERF_ADD("native_bytes_hashed_offthread", static_cast<i64>(offthread_bytes));
    REX_PERF_INC("native_prefetch_hash_async_jobs");
    REX_PERF_ADD("native_prefetch_hash_async_us",
                 frequency ? static_cast<i64>(ticks * 1000000 / frequency) : 0);
  }
}

void NativeResidency::ApplyPrefetchHashes(IPhysicalMemory& memory, SharedMemory& shared_memory) {
  // Vulkan uploads never leave the command processor. Asynchronously this runs after the helper
  // is joined and before the first draw starts its render pass; otherwise at IssueSwap.
  for (VertexRange& range : prefetch_ranges_) {
    if (!range.hash_ready) {
      continue;
    }
    Entry& entry = *range.entry;
    if (prefetch_deferred_revalidate_frame_ && !range.hash_eligible) {
      range.accepted = true;
      continue;
    }
    const u8* source = GuestBytes(memory, range.start, range.length);
    if (!source) {
      continue;
    }
    const u64 hash = range.hash;
    // THP8 (5a10da73): the mandatory prefetch hash proves guest memory still matches the prior
    // upload, and the write sequence proves that upload unclobbered, so copying again adds
    // nothing. The old sequence is kept, see VertexRange::uploaded.
    if (prefetch_reuse_frame_ && entry.hash_valid && hash == entry.hash &&
        shared_memory.MaxWriteSeq(range.start, range.length) <= entry.upload_seq) {
      range.accepted = true;
      continue;
    }
    const u64 upload_tick = phase_timers_frame_ ? Clock::GetHostTickCount() : 0;
    const bool uploaded = shared_memory.UploadRangeUnwatched(range.start, range.length, source);
    if (phase_timers_frame_) {
      cp_phase_timers::Add(cp_phase_timers::Phase::kPrefetchUpload,
                           Clock::GetHostTickCount() - upload_tick);
    }
    if (!uploaded) {
      u64 prefetch_record_epoch = entry.prefetch_record_epoch;
      entry = Entry{};
      entry.prefetch_record_epoch = prefetch_record_epoch;
      continue;
    }
    range.accepted = true;
    range.uploaded = true;
    REX_PERF_DEFERRED_INC("native_prefetch_ranges");
  }

  // Stamp only after every copy: overlapping windows hold the same guest bytes, and MaxWriteSeq
  // then records the final batch state instead of one copy looking clobbered by the next.
  for (const VertexRange& range : prefetch_ranges_) {
    if (!range.accepted) {
      continue;
    }
    Entry& entry = *range.entry;
    entry.hash = range.hash;
    entry.hash_valid = true;
    entry.last_epoch = frame_epoch_;
    if (range.uploaded) {
      entry.upload_seq = shared_memory.MaxWriteSeq(range.start, range.length);
    }
    entry.prefetched = true;
  }
  prefetch_ranges_.clear();
}

void NativeResidency::PrefetchFrame(IPhysicalMemory& memory, SharedMemory& shared_memory) {
  if (!prefetch_frame_ || prefetch_ranges_.empty()) {
    return;
  }
  PreparePrefetchHashes();
  HashPreparedPrefetchRanges(memory, false);
  ApplyPrefetchHashes(memory, shared_memory);
}

void NativeResidency::EnsurePrefetchHashThread() {
  if (!prefetch_hash_thread_.joinable()) {
    prefetch_hash_thread_ = std::thread(&NativeResidency::PrefetchHashThreadMain, this);
  }
}

void NativeResidency::PrefetchHashThreadMain() {
  platform::SetCurrentThreadName("GPU Hash");
  for (;;) {
    IPhysicalMemory* memory = nullptr;
    bool early_job = false;
    {
      std::unique_lock<std::mutex> lock(prefetch_hash_mutex_);
      prefetch_hash_cv_.wait(lock, [this] {
        return prefetch_hash_stop_ || prefetch_hash_job_ || early_hash_job_;
      });
      if (prefetch_hash_stop_) {
        return;
      }
      if (early_hash_job_) {
        early_hash_job_ = false;
        memory = early_hash_memory_;
        early_job = true;
      } else {
        memory = prefetch_hash_memory_;
        prefetch_hash_job_ = false;
      }
    }

    if (early_job) {
      HashEarlyWave(*memory);
    } else {
      HashPreparedPrefetchRanges(*memory, true);
    }

    {
      std::lock_guard<std::mutex> lock(prefetch_hash_mutex_);
      if (early_job) {
        early_hash_done_ = true;
      } else {
        prefetch_hash_done_ = true;
      }
    }
    prefetch_hash_cv_.notify_one();
  }
}

void NativeResidency::HashEarlyWave(IPhysicalMemory& memory) {
  const u64 job_tick = Clock::GetHostTickCount();
  [[maybe_unused]] u64 bytes = 0;
  for (EarlyRange& range : early_wave_) {
    if (!range.hashed) {
      continue;
    }
    const u8* source = GuestBytes(memory, range.start, range.length);
    if (!source) {
      range.hashed = false;
      continue;
    }
    range.hash = XXH3_64bits(source, range.length);
    bytes += range.length;
  }
  [[maybe_unused]] const u64 ticks = Clock::GetHostTickCount() - job_tick;
  [[maybe_unused]] const u64 frequency = Clock::GetHostTickFrequency();
  REX_PERF_ADD("native_bytes_hashed_early", static_cast<i64>(bytes));
  REX_PERF_INC("native_prefetch_hash_early_jobs");
  REX_PERF_ADD("native_prefetch_hash_early_us",
               frequency ? static_cast<i64>(ticks * 1000000 / frequency) : 0);
}

void NativeResidency::MaybeStartEarlyPrefetchHash(IPhysicalMemory& memory) {
  if (!(early_wave_frame_ || early_cost_frame_) || early_cost_posted_) {
    return;
  }
  if (++early_cost_draws_ < early_cost_draw_threshold_) {
    return;
  }
  // One post per frame whatever happens next.
  early_cost_posted_ = true;
  if (current_frame_ranges_.empty()) {
    return;
  }
  // Copied out: current_frame_ranges_ keeps growing and may reallocate under the helper. Index
  // aligned, refusals included, so the adoption mapping holds after a refusal.
  early_wave_.clear();
  early_wave_.reserve(current_frame_ranges_.size());
  bool any = false;
  for (const VertexRange& range : current_frame_ranges_) {
    const bool ok = range.length && range.start < SharedMemory::kBufferSize &&
                    SharedMemory::kBufferSize - range.start >= range.length;
    early_wave_.push_back({range.start, range.length, 0, ok});
    any = any || ok;
  }
  if (!any) {
    early_wave_.clear();
    return;
  }

  EnsurePrefetchHashThread();
  {
    std::lock_guard<std::mutex> lock(prefetch_hash_mutex_);
    // One job at a time; a frame whose first draws bailed out of BeginSubmission may still have
    // the swap time job outstanding, and skipping the probe beats serializing the two.
    if (prefetch_hash_pending_ || prefetch_hash_job_ || prefetch_hash_done_) {
      return;
    }
    early_hash_memory_ = &memory;
    early_hash_done_ = false;
    early_hash_job_ = true;
    early_hash_pending_ = true;
  }
  prefetch_hash_cv_.notify_one();
}

void NativeResidency::JoinEarlyPrefetchHash() {
  if (!early_hash_pending_) {
    return;
  }
  const u64 wait_tick = Clock::GetHostTickCount();
  {
    std::unique_lock<std::mutex> lock(prefetch_hash_mutex_);
    prefetch_hash_cv_.wait(lock, [this] { return early_hash_done_; });
    early_hash_done_ = false;
    early_hash_memory_ = nullptr;
  }
  [[maybe_unused]] const u64 ticks = Clock::GetHostTickCount() - wait_tick;
  [[maybe_unused]] const u64 frequency = Clock::GetHostTickFrequency();
  REX_PERF_DEFERRED_ADD("native_prefetch_hash_early_wait_us",
                        frequency ? static_cast<i64>(ticks * 1000000 / frequency) : 0);
  early_hash_pending_ = false;
  // Stamped with the epoch of the frame that recorded the ranges; the latch increments it right
  // after, which makes the adoption in PreparePrefetchHashes single use.
  if (early_wave_frame_) {
    early_wave_adoptable_ = true;
    early_wave_epoch_ = frame_epoch_;
  }
}

bool NativeResidency::StartAsyncPrefetchHashes(IPhysicalMemory& memory) {
  if (!prefetch_hash_async_frame_ || prefetch_ranges_.empty()) {
    return false;
  }
  PreparePrefetchHashes();
  if (std::none_of(prefetch_ranges_.begin(), prefetch_ranges_.end(),
                   [](const VertexRange& range) { return range.hash_eligible; })) {
    prefetch_ranges_.clear();
    return false;
  }

  EnsurePrefetchHashThread();
  {
    std::lock_guard<std::mutex> lock(prefetch_hash_mutex_);
    REX_ASSERT(!prefetch_hash_pending_ && !prefetch_hash_job_ && !prefetch_hash_done_);
    prefetch_hash_memory_ = &memory;
    prefetch_hash_done_ = false;
    prefetch_hash_job_ = true;
    prefetch_hash_pending_ = true;
  }
  prefetch_hash_cv_.notify_one();
  return true;
}

void NativeResidency::FinishAsyncPrefetch(IPhysicalMemory& memory, SharedMemory& shared_memory) {
  if (!prefetch_hash_pending_) {
    return;
  }
  const u64 wait_tick = Clock::GetHostTickCount();
  {
    std::unique_lock<std::mutex> lock(prefetch_hash_mutex_);
    prefetch_hash_cv_.wait(lock, [this] { return prefetch_hash_done_; });
    prefetch_hash_done_ = false;
    prefetch_hash_memory_ = nullptr;
  }
  [[maybe_unused]] const u64 ticks = Clock::GetHostTickCount() - wait_tick;
  [[maybe_unused]] const u64 frequency = Clock::GetHostTickFrequency();
  REX_PERF_DEFERRED_ADD("native_prefetch_hash_async_wait_us",
                        frequency ? static_cast<i64>(ticks * 1000000 / frequency) : 0);
  prefetch_hash_pending_ = false;
  ApplyPrefetchHashes(memory, shared_memory);
}

void NativeResidency::DiscardAsyncPrefetch() {
  if (!prefetch_hash_pending_) {
    return;
  }
  {
    std::unique_lock<std::mutex> lock(prefetch_hash_mutex_);
    prefetch_hash_cv_.wait(lock, [this] { return prefetch_hash_done_; });
    prefetch_hash_done_ = false;
    prefetch_hash_memory_ = nullptr;
  }
  prefetch_hash_pending_ = false;
  prefetch_ranges_.clear();
}

void NativeResidency::BeginDraw(bool allowed) {
  draw_index_residency_allowed_ = native_index_frame_ && allowed;
  draw_vertex_residency_allowed_ = native_vertex_frame_ && allowed;
  draw_index_native_ = false;
  draw_used_native_ = false;
  draw_fell_back_ = false;
}

void NativeResidency::EndDraw() {
  if (draw_fell_back_) {
    // Any range asked of the emulated path armed the watch this path avoids: a fallback draw.
    ++frame_fallback_draws_;
    REX_PERF_DEFERRED_INC("native_fallback_draws");
  } else if (draw_used_native_) {
    ++frame_native_draws_;
    REX_PERF_DEFERRED_INC("native_draws");
  }
  draw_used_native_ = false;
  draw_fell_back_ = false;
}

void NativeResidency::NoteResolveDestination(u32 start, u32 length) {
  if (!length || start >= SharedMemory::kBufferSize) {
    return;
  }
  length = std::min(length, SharedMemory::kBufferSize - start);
  u32 page_first = start >> kResolvePageSizeLog2;
  u32 page_last = (start + length - 1) >> kResolvePageSizeLog2;
  for (u32 page = page_first; page <= page_last; ++page) {
    resolve_pages_[page >> 6] |= u64(1) << (page & 63);
  }
}

bool NativeResidency::IntersectsResolveDestination(u32 start, u32 length) const {
  if (!length || start >= SharedMemory::kBufferSize) {
    return false;
  }
  length = std::min(length, SharedMemory::kBufferSize - start);
  u32 page_first = start >> kResolvePageSizeLog2;
  u32 page_last = (start + length - 1) >> kResolvePageSizeLog2;
  for (u32 page = page_first; page <= page_last; ++page) {
    if (resolve_pages_[page >> 6] & (u64(1) << (page & 63))) {
      return true;
    }
  }
  return false;
}

bool NativeResidency::UploadRange(IPhysicalMemory& memory, SharedMemory& shared_memory, u32 start,
                                  u32 length, Entry& entry, u64 hash, bool hash_valid) {
  // Guest bytes verbatim, as the emulated path uploads them; the shaders swap what they fetch.
  u64 upload_seq = 0;
  const u8* source = GuestBytes(memory, start, length);
  if (!source || !shared_memory.UploadRangeUnwatched(start, length, source, &upload_seq)) {
    // What did land is what guest memory holds, but the range is not resident: drop the claim.
    u64 prefetch_record_epoch = entry.prefetch_record_epoch;
    entry = Entry{};
    entry.prefetch_record_epoch = prefetch_record_epoch;
    return false;
  }
  entry.hash = hash;
  entry.hash_valid = hash_valid;
  entry.last_epoch = frame_epoch_;
  entry.upload_seq = upload_seq;
  entry.prefetched = false;
  return true;
}

NativeResidency::VertexRangeResult NativeResidency::RequestVertexRange(IPhysicalMemory& memory,
                                                                       SharedMemory& shared_memory,
                                                                       u32 start, u32 length,
                                                                       bool caller_cache_hit) {
  if (!length || start >= SharedMemory::kBufferSize ||
      (SharedMemory::kBufferSize - start) < length) {
    return caller_cache_hit && !verify_frame_ ? VertexRangeResult::kCallerCacheHit
                                              : VertexRangeResult::kFallback;
  }
  if (caller_cache_hit && !verify_frame_ && !prefetch_frame_) {
    // The old cache fast path: without frame ahead recording no table operation is owed.
    return VertexRangeResult::kCallerCacheHit;
  }
  const u8* guest = GuestBytes(memory, start, length);
  if (!guest) {
    return VertexRangeResult::kFallback;
  }
  if (range_head_prefetch_frame_) {
    // THP8 (d2144f35): start the first eight cache lines moving before the table lookup, resolve
    // exclusion and write sequence query, so a later inline fingerprint overlaps their latency.
    // Clamped to the range so no hint leaves the validated guest window.
    for (u32 offset = 0; offset < std::min(length, u32(8 * 64)); offset += 64) {
      __builtin_prefetch(guest + offset, 0, 0);
    }
  }

  u64 key = RangeKey(start, length);
  if (!dedup_frame_) {
    // Paranoia mode: no fingerprint is believed and nothing is recorded, so turning dedup back
    // on starts from a clean table.
    if (range_table_.erase(key)) {
      ++range_table_generation_;
    }
    Entry scratch;
    return UploadRange(memory, shared_memory, start, length, scratch, 0, false)
               ? VertexRangeResult::kNative
               : VertexRangeResult::kFallback;
  }

  // The entry is also the first seen marker for prefetch. Node pointers survive rehash; any erase
  // invalidates the front cache through the generation. Mixing both key halves avoids clustering
  // of repeated sizes in the low bits.
  u64 cache_hash = (key ^ (key >> 32)) * UINT64_C(11400714819323198485);
  auto& cached_set = cached_vertex_ranges_[cache_hash >> (64 - kRangeCacheSetBits)];
  Entry* entry_pointer = nullptr;
  bool inserted = false;
  if (cached_set[0].generation == range_table_generation_ && cached_set[0].key == key) {
    entry_pointer = cached_set[0].entry;
  } else if (cached_set[1].generation == range_table_generation_ && cached_set[1].key == key) {
    std::swap(cached_set[0], cached_set[1]);
    entry_pointer = cached_set[0].entry;
  }
  if (!entry_pointer) {
    auto [it, was_inserted] = range_table_.try_emplace(key, Entry{});
    entry_pointer = &it->second;
    inserted = was_inserted;
    cached_set[1] = cached_set[0];
    cached_set[0] = {key, range_table_generation_, entry_pointer};
  }
  Entry& entry = *entry_pointer;
  if (prefetch_frame_ && entry.prefetch_record_epoch != frame_epoch_) {
    entry.prefetch_record_epoch = frame_epoch_;
    current_frame_ranges_.push_back({start, length, 0, &entry});
  }

  if (caller_cache_hit && !verify_frame_ && !entry.prefetched) {
    return VertexRangeResult::kCallerCacheHit;
  }
  if (length > hash_max_bytes_frame_) {
    // Hashing and copying this much every frame costs more than the watch it saves.
    return VertexRangeResult::kFallback;
  }
  // Ahead of the dedup: a resolve can land on a range stamped earlier this frame, after which
  // guest memory is the stale copy. Refused for the rest of the session.
  if (IntersectsResolveDestination(start, length)) {
    return VertexRangeResult::kFallback;
  }

  // Below the threshold the range is copied unconditionally with no fingerprint; everything else
  // behaves the same. The oracle forces fingerprints.
  const bool hash_this = verify_frame_ || length >= hash_min_bytes_frame_;

  if (inserted || entry.blacklisted) {
    if (!hash_this) {
      return UploadRange(memory, shared_memory, start, length, entry, 0, false)
                 ? VertexRangeResult::kNative
                 : VertexRangeResult::kFallback;
    }
    REX_PERF_DEFERRED_ADD("native_bytes_hashed", length);
    u64 hash = XXH3_64bits(guest, length);
    return UploadRange(memory, shared_memory, start, length, entry, hash, true)
               ? VertexRangeResult::kNative
               : VertexRangeResult::kFallback;
  }

  // Was anything written into the buffer over this window since the entry was stamped? An
  // overlapping window's upload or an emulated page upload both leave guest memory alone, so only
  // the buffer's write sequence sees them, and it is asked on every hit path.
  const u64 max_write_seq = shared_memory.MaxWriteSeq(start, length);
  const bool clobbered = max_write_seq > entry.upload_seq;
  if (clobbered) {
    REX_PERF_DEFERRED_INC("native_seq_evictions");
  }

  if (entry.prefetched) {
    // A prefetch is a prediction; the first consumer proves the bytes unchanged even when the
    // caller's fetch constant cache says resident.
    entry.prefetched = false;
    const u64 validation_tick = phase_timers_frame_ ? Clock::GetHostTickCount() : 0;
    // THP8 (bf616871): the helper may already hold the fingerprint; it is believed only on an
    // exact range match, otherwise this hashes inline. Validation is never skipped.
    u64 hash;
    if (!TryTakeSpeculativeHash(start, length, &hash)) {
      REX_PERF_DEFERRED_ADD("native_bytes_hashed", length);
      hash = XXH3_64bits(guest, length);
    }
    NoteSpeculativeConsumption(start, length);
    if (phase_timers_frame_) {
      cp_phase_timers::Add(cp_phase_timers::Phase::kFirstConsumerValidation,
                           Clock::GetHostTickCount() - validation_tick);
    }
    if (entry.hash_valid && hash == entry.hash &&
        (!clobbered || prefetch_deferred_revalidate_frame_)) {
      // THP8 (cc588f3f): a full hash match proves guest memory unchanged; resolve destinations
      // were refused above and every other writer over the window copies the same guest bytes, so
      // adopt the newest sequence instead of restoring identical bytes inside the render pass.
      if (clobbered) {
        entry.upload_seq = max_write_seq;
      }
      entry.last_epoch = frame_epoch_;
      REX_PERF_DEFERRED_INC("native_prefetch_hits");
      return VertexRangeResult::kNative;
    }
    REX_PERF_DEFERRED_INC("native_prefetch_misses");
    return UploadRange(memory, shared_memory, start, length, entry, hash, true)
               ? VertexRangeResult::kNative
               : VertexRangeResult::kFallback;
  }

  if (!clobbered && entry.last_epoch == frame_epoch_) {
    // Already resident this frame, the common shared vertex buffer case.
    if (!verify_frame_) {
      return VertexRangeResult::kNative;
    }
  }

  if (!hash_this) {
    return UploadRange(memory, shared_memory, start, length, entry, 0, false)
               ? VertexRangeResult::kNative
               : VertexRangeResult::kFallback;
  }

  REX_PERF_DEFERRED_ADD("native_bytes_hashed", length);
  u64 hash = XXH3_64bits(guest, length);
  if (!entry.hash_valid) {
    // Nothing to compare against: copy and establish the fingerprint.
    return UploadRange(memory, shared_memory, start, length, entry, hash, true)
               ? VertexRangeResult::kNative
               : VertexRangeResult::kFallback;
  }
  if (hash == entry.hash && !clobbered) {
    // Static geometry: one hash per frame, no copy.
    entry.last_epoch = frame_epoch_;
    return VertexRangeResult::kNative;
  }
  // The oracle's verdicts are about guest rewrites, so only when the fingerprint itself moved.
  if (hash != entry.hash && verify_frame_ && entry.last_epoch == frame_epoch_) {
    // Copied earlier this frame and rewritten since: a frame granular fingerprint is not enough.
    entry.blacklisted = true;
    REXGPU_WARN(
        "gpu_native_verify: range 0x{:08X} + 0x{:X} bytes was rewritten by the guest inside one "
        "frame; copying it per draw from now on",
        start, length);
  } else if (hash != entry.hash && verify_frame_ && caller_cache_hit &&
             verify_stale_warnings_++ < kVerifyWarningLimit) {
    REXGPU_WARN(
        "gpu_native_verify: range 0x{:08X} + 0x{:X} bytes was rewritten in place while its fetch "
        "constant stayed put; the vertex buffer residency cache would have missed it ({} of at "
        "most {} reports)",
        start, length, verify_stale_warnings_, kVerifyWarningLimit);
    if (verify_stale_warnings_ == kVerifyWarningLimit) {
      REXGPU_WARN(
          "gpu_native_verify: further in-place rewrite reports suppressed; the oracle keeps "
          "re-reading and re-uploading these ranges regardless");
    }
  }
  return UploadRange(memory, shared_memory, start, length, entry, hash, true)
             ? VertexRangeResult::kNative
             : VertexRangeResult::kFallback;
}

bool NativeResidency::LastRequestedRangeHash(u32 start, u32 length, u64* out) const {
  if (!out) {
    return false;
  }
  auto it = range_table_.find(RangeKey(start, length));
  if (it != range_table_.end() && it->second.hash_valid) {
    *out = it->second.hash;
    return true;
  }
  it = range_table_.find(ConversionSourceKey(start, length));
  if (it != range_table_.end() && it->second.hash_valid) {
    *out = it->second.hash;
    return true;
  }
  *out = 0;
  return false;
}

bool NativeResidency::MayFingerprintConversionSource(const void* guest_source, u32 start,
                                                     u32 length) {
  if (!draw_index_residency_allowed_) {
    // Not a candidate, so not a fallback; the cache keeps its watch.
    return false;
  }
  auto fall_back = [&]() {
    NoteDrawFallback();
    return false;
  };
  if (!length || start >= SharedMemory::kBufferSize ||
      (SharedMemory::kBufferSize - start) < length) {
    return fall_back();
  }
  if (length > hash_max_bytes_frame_) {
    return fall_back();
  }
  // With dedup off, or under the oracle, every reuse is re-checked against the guest bytes. No
  // resolve guard: nothing is copied into the buffer for a conversion.
  bool fingerprint_reuse = verify_frame_ || !dedup_frame_;
  u64 key = ConversionSourceKey(start, length);
  auto it = range_table_.find(key);
  if (it != range_table_.end() && it->second.blacklisted) {
    // Caught rewriting itself inside a frame: watched again. Stamped so the sweep keeps it.
    it->second.last_epoch = frame_epoch_;
    return fall_back();
  }
  if (fingerprint_reuse) {
    // Taken before the conversion reads the indices.
    REX_PERF_DEFERRED_ADD("native_bytes_hashed", length);
    Entry& entry =
        (it != range_table_.end()) ? it->second : range_table_.try_emplace(key, Entry{}).first->second;
    entry.hash = XXH3_64bits(guest_source, length);
    entry.hash_valid = true;
    entry.last_epoch = frame_epoch_;
  }
  NoteDrawNativeUsed();
  return true;
}

bool NativeResidency::IsConversionSourceUnchanged(const void* guest_source, u32 start,
                                                  u32 length) {
  if (!verify_frame_ && dedup_frame_) {
    // The epoch rule: the converted index cache empties itself at every frame boundary.
    return true;
  }
  auto it = range_table_.find(ConversionSourceKey(start, length));
  if (it == range_table_.end()) {
    return true;
  }
  if (it->second.blacklisted) {
    return false;
  }
  if (!it->second.hash_valid) {
    return true;
  }
  REX_PERF_DEFERRED_ADD("native_bytes_hashed", length);
  if (XXH3_64bits(guest_source, length) == it->second.hash) {
    return true;
  }
  if (verify_frame_) {
    it->second.blacklisted = true;
    REXGPU_WARN(
        "gpu_native_verify: converted index source 0x{:08X} + 0x{:X} bytes was rewritten by the "
        "guest inside one frame; watching it again for the rest of the run",
        start, length);
  }
  return false;
}

// The primitive processor hooks, here so the whole native path sits in one translation unit.
// On success the caller switches kGuestDMA to kHostConverted with this handle; every other result
// field stays as the guest DMA path computed it because the bytes are unchanged.
bool VulkanPrimitiveProcessor::TryMakeIndexBufferNativelyResident(
    const void* guest_indices, u32 guest_index_base, u32 size_bytes,
    xenos::IndexFormat host_index_format, u32 index_count, bool host_vertex_shader_is_vertex,
    size_t& host_index_buffer_handle_out) {
  if (!size_bytes || !index_count) {
    return false;
  }
  NativeResidency* residency = command_processor_.GetNativeResidency();
  if (!residency || !residency->IsIndexResidencyAllowedForDraw()) {
    return false;
  }
  auto fall_back = [&]() {
    residency->NoteDrawFallback();
    return false;
  };
  if (!host_vertex_shader_is_vertex) {
    // Point sprite, rectangle list and tessellation modes load the index in the shader from the
    // shared memory buffer.
    return fall_back();
  }
  if (host_index_format == xenos::IndexFormat::kInt32 && !AreFull32BitVertexIndicesUsed()) {
    // Without fullDrawIndexUint32 the shader loads 32 bit indices from the shared memory buffer.
    return fall_back();
  }
  if (residency->IntersectsResolveDestination(guest_index_base, size_bytes)) {
    return fall_back();
  }

  size_t handle;
  void* host_indices = RequestHostConvertedIndexBufferForCurrentFrame(
      host_index_format, index_count, false, guest_index_base, handle);
  if (!host_indices) {
    return fall_back();
  }
  // Byte for byte: the vertex shader swaps the fetched index and the reset index was normalized
  // by the caller.
  std::memcpy(host_indices, guest_indices, size_bytes);

  host_index_buffer_handle_out = handle;
  residency->NoteDrawIndexNative();
  REX_PERF_DEFERRED_ADD("native_bytes_uploaded", size_bytes);
  return true;
}

bool VulkanPrimitiveProcessor::MayFingerprintConversionSource(const void* guest_source, u32 base,
                                                              u32 size_bytes) {
  NativeResidency* residency = command_processor_.GetNativeResidency();
  return residency && residency->MayFingerprintConversionSource(guest_source, base, size_bytes);
}

bool VulkanPrimitiveProcessor::IsConversionSourceUnchanged(const void* guest_source, u32 base,
                                                           u32 size_bytes) {
  NativeResidency* residency = command_processor_.GetNativeResidency();
  return !residency || residency->IsConversionSourceUnchanged(guest_source, base, size_bytes);
}

void NativeResidency::EnsureSpeculativeThread() {
  if (!speculative_thread_.joinable()) {
    speculative_thread_ = std::thread(&NativeResidency::SpeculativeThreadMain, this);
  }
}

void NativeResidency::SpeculativeThreadMain() {
  platform::SetCurrentThreadName("GPU Validate");
  for (;;) {
    // Parks cheaply while no frame is active: entered by a flag, left by yielding.
    speculative_parked_.store(true, std::memory_order_release);
    while (!speculative_active_.load(std::memory_order_acquire)) {
      if (speculative_stop_.load(std::memory_order_acquire)) {
        return;
      }
      std::this_thread::yield();
    }
    speculative_parked_.store(false, std::memory_order_release);
    if (speculative_stop_.load(std::memory_order_acquire)) {
      return;
    }

    IPhysicalMemory* memory = speculative_memory_;
    const u32 count = static_cast<u32>(speculative_plan_.size());
    u32 i = speculative_worker_index_.load(std::memory_order_relaxed);
    while (i < count && speculative_active_.load(std::memory_order_acquire)) {
      // Never more than kSpeculativeLead entries ahead of the CP: this bound is the whole safety
      // argument, keeping the gap between fingerprint and draw to a few draws.
      const u32 cp = speculative_cp_index_.load(std::memory_order_acquire);
      if (i >= cp + kSpeculativeLead) {
        std::this_thread::yield();
        continue;
      }
      SpeculativeSlot& slot = speculative_plan_[i];
      if (slot.length && memory) {
        if (const u8* source = GuestBytes(*memory, slot.start, slot.length)) {
          slot.hash = XXH3_64bits(source, slot.length);
          slot.ready.store(1, std::memory_order_release);
          REX_PERF_ADD("native_bytes_hashed", slot.length);
        }
      }
      ++i;
      speculative_worker_index_.store(i, std::memory_order_relaxed);
    }

    // Drained, or the frame closed: wait for the CP to close it.
    while (speculative_active_.load(std::memory_order_acquire)) {
      if (speculative_stop_.load(std::memory_order_acquire)) {
        return;
      }
      std::this_thread::yield();
    }
  }
}

void NativeResidency::BeginSpeculativeFrame(IPhysicalMemory& memory) {
  if (!validate_speculative_frame_) {
    return;
  }
  // The order the previous frame consumed becomes this frame's plan; an empty plan hashes inline.
  speculative_plan_.clear();
  speculative_plan_.reserve(speculative_order_next_.size());
  for (const auto& range : speculative_order_next_) {
    SpeculativeSlot slot;
    slot.start = range.first;
    slot.length = range.second;
    speculative_plan_.push_back(slot);
  }
  speculative_order_next_.clear();
  speculative_cp_index_.store(0, std::memory_order_relaxed);
  speculative_worker_index_.store(0, std::memory_order_relaxed);
  speculative_memory_ = &memory;
  if (!speculative_plan_.empty()) {
    EnsureSpeculativeThread();
    speculative_active_.store(true, std::memory_order_release);
  }
}

void NativeResidency::EndSpeculativeFrame() {
  if (!speculative_active_.load(std::memory_order_acquire)) {
    speculative_memory_ = nullptr;
    return;
  }
  // Close the window, and (unlike the fork, which only bounded this handoff) wait for the helper
  // to park before the plan or the memory pointer it reads can be rewritten.
  speculative_active_.store(false, std::memory_order_release);
  while (speculative_thread_.joinable() && !speculative_parked_.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }
  speculative_memory_ = nullptr;
}

bool NativeResidency::TryTakeSpeculativeHash(u32 start, u32 length, u64* out) {
  if (!validate_speculative_frame_) {
    return false;
  }
  const u32 index = speculative_cp_index_.load(std::memory_order_relaxed);
  if (index >= speculative_plan_.size()) {
    return false;
  }
  SpeculativeSlot& slot = speculative_plan_[index];
  if (slot.start != start || slot.length != length) {
    REX_PERF_DEFERRED_INC("native_speculative_validation_mispredicts");
    return false;
  }
  if (slot.ready.load(std::memory_order_acquire) != 1) {
    REX_PERF_DEFERRED_INC("native_speculative_validation_misses");
    return false;
  }
  *out = slot.hash;
  REX_PERF_DEFERRED_INC("native_speculative_validation_hits");
  return true;
}

void NativeResidency::NoteSpeculativeConsumption(u32 start, u32 length) {
  if (!validate_speculative_frame_) {
    return;
  }
  speculative_order_next_.emplace_back(start, length);
  const u32 index = speculative_cp_index_.load(std::memory_order_relaxed);
  if (index < speculative_plan_.size()) {
    speculative_cp_index_.store(index + 1, std::memory_order_release);
  }
}

}  // namespace rex::gpu::vulkan
