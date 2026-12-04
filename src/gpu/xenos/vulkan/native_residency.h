/**
 * @file        gpu/xenos/vulkan/native_residency.h
 * @brief       Native residency draw path policy (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <rex/guest.h>
#include <rex/types.h>

#include "gpu/xenos/shared_memory.h"
#include "gpu/xenos/xenos_settings.h"

namespace rex::gpu::vulkan {

/**
 * THP8 (a4fe91a1): policy for the native residency draw path. Instead of making draw data visible
 * by write watching guest memory inside the shared memory buffer, the data is copied out of guest
 * memory as the draw is issued, trading an mprotect per invalidated range for a copy.
 *
 * Index buffers are copied into the primitive processor's per frame index pool
 * (VulkanPrimitiveProcessor::TryMakeIndexBufferNativelyResident). Vertex buffers stay at their
 * guest offsets in the shared memory buffer and are copied there with
 * SharedMemory::UploadRangeUnwatched, only when their fingerprint moved.
 *
 * Command processor thread only, unsynchronized. With gpu.xenos.native_residency off the only work
 * is the per frame latch.
 */
class NativeResidency {
 public:
  explicit NativeResidency(XenosSettings& settings);
  ~NativeResidency();
  NativeResidency(const NativeResidency&) = delete;
  NativeResidency& operator=(const NativeResidency&) = delete;

  /**
   * Frame boundary, from IssueSwap. Latches the mode once per frame so no draw sees the settings
   * change and no frame is half native; judges the fallback latch and sweeps stale entries.
   */
  void LatchFrameModeAtSwap();

  /**
   * Copies the vertex working set of the previous frame before the next frame enters its render
   * pass. Called after BeginSubmission made recording safe.
   */
  void PrefetchFrame(IPhysicalMemory& memory, SharedMemory& shared_memory);

  /**
   * THP8 (87ce92be): the two stage PrefetchFrame. Start hands only the read only guest memory
   * hashes to a persistent helper; Finish joins it and applies the reuse/upload policy on the
   * command processor before the next draw touches any range. Nothing Vulkan facing leaves the CP.
   *
   * @return True when a hash job was started.
   */
  bool StartAsyncPrefetchHashes(IPhysicalMemory& memory);
  void FinishAsyncPrefetch(IPhysicalMemory& memory, SharedMemory& shared_memory);
  /**
   * A frame without a draw owes no upload: waits for its hash job before LatchFrameModeAtSwap
   * reuses the range vectors, then drops it.
   */
  void DiscardAsyncPrefetch();

  /**
   * THP8 (bf616871): frame boundary of speculative first consumer validation. End closes the
   * previous frame's helper window before its plan is reused; Begin promotes that frame's
   * observed consumption order into the new plan.
   */
  void BeginSpeculativeFrame(IPhysicalMemory& memory);
  void EndSpeculativeFrame();

  /**
   * THP8 (341ee2c5, a5d4151d): once per draw after its residency decisions; when the frame
   * reached gpu.xenos.native_prefetch_hash_early_draw draws, copies the ranges recorded so far and
   * posts them to the hash helper. With gpu.xenos.native_prefetch_hash_early the fingerprints are
   * adopted by the next swap's prefetch (the frame ahead job is posted in two waves); with only
   * gpu.xenos.native_prefetch_hash_early_cost they are a throwaway pricing the mid frame stream.
   */
  void MaybeStartEarlyPrefetchHash(IPhysicalMemory& memory);
  /** Joins that job; runs before the swap time post, which owns the helper's one job protocol. */
  void JoinEarlyPrefetchHash();

  bool native_frame() const { return native_frame_; }
  u64 frame_epoch() const { return frame_epoch_; }

  /**
   * Per draw, before the primitive processor runs.
   *
   * @param allowed False for draws that stay emulated whatever the settings, currently memexport
   *        draws, whose shaders read the index buffer from the shared memory buffer.
   */
  void BeginDraw(bool allowed);
  bool IsIndexResidencyAllowedForDraw() const { return draw_index_residency_allowed_; }
  bool IsVertexResidencyAllowedForDraw() const { return draw_vertex_residency_allowed_; }
  bool WasIndexNativeForDraw() const { return draw_index_native_; }

  // Per draw outcome, totalled once in EndDraw: a draw counts as one native or one fallback draw.
  void NoteDrawNativeUsed() { draw_used_native_ = true; }
  void NoteDrawIndexNative() {
    draw_index_native_ = true;
    draw_used_native_ = true;
  }
  void NoteDrawFallback() { draw_fell_back_ = true; }
  void EndDraw();

  /**
   * Records a resolve destination for the session. Resolves write the shared memory buffer, and
   * guest memory only under readback, so copying guest memory over one would undo it; any native
   * range touching one stays emulated. Fed with the path off too, so the set is complete.
   */
  void NoteResolveDestination(u32 start, u32 length);
  bool IntersectsResolveDestination(u32 start, u32 length) const;

  enum class VertexRangeResult : u8 {
    kCallerCacheHit,
    kNative,
    kFallback,
  };

  /**
   * Records the range for next frame prefetch and makes it readable by the GPU from the shared
   * memory buffer without a write watch, copying it when its fingerprint moved. Ranges below
   * gpu.xenos.native_hash_min_bytes are copied without a fingerprint.
   *
   * @param caller_cache_hit The caller's fetch constant cache considered the range resident.
   * @return kFallback for a range this path refuses (resolve destination, above
   *         native_hash_max_bytes, out of bounds, unstaged); the caller then requests it through
   *         the emulated path.
   */
  VertexRangeResult RequestVertexRange(IPhysicalMemory& memory, SharedMemory& shared_memory,
                                       u32 start, u32 length, bool caller_cache_hit = false);

  /**
   * Census read only accessor; never fingerprints. False when the range is unknown or was kept
   * below gpu.xenos.native_hash_min_bytes.
   */
  bool LastRequestedRangeHash(u32 start, u32 length, u64* out) const;

  /**
   * The converted index cache's half: a range made resident in a frame is trusted for the rest of
   * it, with the cache's own per frame clear as the boundary, instead of the watch.
   */
  bool MayFingerprintConversionSource(const void* guest_source, u32 start, u32 length);

  /** Audits that trust under gpu.xenos.native_verify; a failing range is blacklisted. */
  bool IsConversionSourceUnchanged(const void* guest_source, u32 start, u32 length);

  /**
   * True while the verify oracle wants every range of every draw, bypassing the caller's fetch
   * constant cache, which would hide the intra frame rewrites the oracle looks for.
   */
  bool VerifyBypassesCallerCache() const { return verify_frame_; }

 private:
  static constexpr u32 kResolvePageSizeLog2 = 12;
  static constexpr u32 kResolvePageCount = SharedMemory::kBufferSize >> kResolvePageSizeLog2;
  static constexpr size_t kResolvePageWords = kResolvePageCount / 64;
  static constexpr size_t kExpectedFrameRangeCount = 4096;
  static constexpr size_t kRangeCacheSetBits = 12;
  static constexpr size_t kRangeCacheSetCount = size_t{1} << kRangeCacheSetBits;

  /** Entries older than this many frames are dropped (6-10 s at 60-100 fps). */
  static constexpr u64 kEntryMaxAgeFrames = 600;
  /** The sweep walks the table, so it runs every this many frames (a power of two). */
  static constexpr u64 kEntrySweepPeriodFrames = 64;
  /** Fewer candidate draws than this in a frame neither trips nor resets the latch. */
  static constexpr u64 kLatchMinCandidateDraws = 32;
  /** Consecutive frames above a 50% fallback ratio before the master setting is cleared. */
  static constexpr u32 kLatchFrameCount = 3;
  static constexpr u32 kVerifyWarningLimit = 32;

  struct Entry {
    /** XXH3 of the guest bytes when last copied in, meaningful only with hash_valid. */
    u64 hash = 0;
    /** Ranges below native_hash_min_bytes carry no fingerprint; XXH3 may return 0. */
    bool hash_valid = false;
    /** Frame epoch the range was last made resident in. */
    u64 last_epoch = 0;
    /**
     * The buffer's page write sequence when last copied in (SharedMemory::MaxWriteSeq). The hash
     * says what guest memory held, this what the buffer held; a hit needs both.
     */
    u64 upload_seq = 0;
    /** Set by prefetch, cleared by the first draw that validates the fingerprint. */
    bool prefetched = false;
    /** Proven wrong by the verify oracle: copied on every request for the rest of the run. */
    bool blacklisted = false;
    /** Epoch the range was first seen for the next prefetch wave. */
    u64 prefetch_record_epoch = 0;
  };

  static constexpr u64 RangeKey(u32 start, u32 length) {
    return u64(start) | (u64(length) << 32);
  }

  // Conversion sources share the table but not the entries: their epoch does not mean "in the
  // buffer". The tag bit keeps the key spaces apart; no range is 2 GB long.
  static constexpr u64 kConversionSourceKeyBit = u64(1) << 63;
  static constexpr u64 ConversionSourceKey(u32 start, u32 length) {
    return RangeKey(start, length) | kConversionSourceKeyBit;
  }

  bool UploadRange(IPhysicalMemory& memory, SharedMemory& shared_memory, u32 start, u32 length,
                   Entry& entry, u64 hash, bool hash_valid);

  XenosSettings& settings_;

  u64 frame_epoch_ = 0;
  bool native_frame_ = false;
  bool native_index_frame_ = false;
  bool native_vertex_frame_ = false;
  bool dedup_frame_ = true;
  bool verify_frame_ = false;
  bool prefetch_frame_ = false;
  bool prefetch_reuse_frame_ = false;                // THP8 (5a10da73)
  bool prefetch_deferred_revalidate_frame_ = false;  // THP8 (cc588f3f)
  bool phase_timers_frame_ = false;                  // THP8 (380bead8)
  bool prefetch_hash_async_frame_ = false;           // THP8 (87ce92be)
  // THP8 (341ee2c5): the mid frame cost probe.
  bool early_cost_frame_ = false;
  u32 early_cost_draw_threshold_ = 0;
  u32 early_cost_draws_ = 0;
  bool early_cost_posted_ = false;
  // THP8 (a5d4151d): the adoptable early wave.
  bool early_wave_frame_ = false;
  bool range_head_prefetch_frame_ = false;  // THP8 (d2144f35)
  bool early_wave_adoptable_ = false;
  u64 early_wave_epoch_ = 0;
  u32 hash_max_bytes_frame_ = 0;
  /** Forced to 0 in verify frames so the oracle never grades a frame without fingerprints. */
  u32 hash_min_bytes_frame_ = 0;
  bool draw_index_residency_allowed_ = false;
  bool draw_vertex_residency_allowed_ = false;
  bool draw_index_native_ = false;
  bool draw_used_native_ = false;
  bool draw_fell_back_ = false;

  u64 frame_native_draws_ = 0;
  u64 frame_fallback_draws_ = 0;
  u32 latch_streak_ = 0;
  u32 verify_stale_warnings_ = 0;

  /**
   * Cross frame fingerprints keyed by (guest offset, length), cleared when the path is switched
   * on. Overlapping windows are invisible to the key; the buffer's page write sequence sees them.
   */
  std::unordered_map<u64, Entry> range_table_;

  /**
   * Two way front cache keyed by the whole range; any table erase bumps the generation, which
   * invalidates every cached pointer.
   */
  struct CachedVertexRange {
    u64 key = 0;
    u64 generation = 0;
    Entry* entry = nullptr;
  };
  std::array<std::array<CachedVertexRange, 2>, kRangeCacheSetCount> cached_vertex_ranges_{};
  u64 range_table_generation_ = 1;

  struct VertexRange {
    u32 start;
    u32 length;
    /** Prefetch scratch: the fingerprint, and the entry stamped after every copy. */
    u64 hash = 0;
    Entry* entry = nullptr;
    /**
     * THP8 (5a10da73): this wave copied the range. A reused range keeps its earlier upload
     * sequence, so a later overlapping copy in the same wave reads as a clobber to the first
     * consumer.
     */
    bool uploaded = false;
    // THP8 (87ce92be): prepared on the CP before the helper starts, written by the helper, read
    // by the CP after the completion wait.
    bool hash_eligible = false;
    bool hash_ready = false;
    /** The reuse/upload decision succeeded; the second pass may stamp the entry. */
    bool accepted = false;
  };
  std::vector<VertexRange> current_frame_ranges_;
  std::vector<VertexRange> prefetch_ranges_;

  void PreparePrefetchHashes();
  void HashPreparedPrefetchRanges(IPhysicalMemory& memory, bool offthread);
  void ApplyPrefetchHashes(IPhysicalMemory& memory, SharedMemory& shared_memory);
  void EnsurePrefetchHashThread();
  void PrefetchHashThreadMain();

  std::thread prefetch_hash_thread_;
  std::mutex prefetch_hash_mutex_;
  std::condition_variable prefetch_hash_cv_;
  IPhysicalMemory* prefetch_hash_memory_ = nullptr;
  bool prefetch_hash_stop_ = false;
  bool prefetch_hash_job_ = false;
  bool prefetch_hash_done_ = false;
  bool prefetch_hash_pending_ = false;
  // THP8 (341ee2c5): a second job on the same helper; never in flight with the swap time one.
  /** Index aligned with current_frame_ranges_ at the post, refusals included. */
  struct EarlyRange {
    u32 start;
    u32 length;
    u64 hash;
    bool hashed;
  };
  std::vector<EarlyRange> early_wave_;
  void HashEarlyWave(IPhysicalMemory& memory);
  bool early_hash_job_ = false;
  bool early_hash_done_ = false;
  bool early_hash_pending_ = false;
  IPhysicalMemory* early_hash_memory_ = nullptr;

  // THP8 (bf616871): speculative first consumer validation (gpu.xenos.native_validate_speculative).
  // First consumer validation cannot be skipped, and hashing the prefetched set at the swap would
  // leave a window in which a guest rewrite draws unvalidated. Instead a helper replays the order
  // in which the previous frame first consumed its prefetched ranges, capped kSpeculativeLead
  // entries ahead of the command processor, so a speculative hash is a few draws old. It is used
  // only on an exact (start, length) match of a ready slot; anything else hashes inline, and the
  // clobber check still runs on the CP. Dispatch is lock free: a condition variable round trip
  // costs 16x the work of one range.
  static constexpr u32 kSpeculativeLead = 4;

  struct SpeculativeSlot {
    u32 start = 0;
    u32 length = 0;
    u64 hash = 0;
    /** 0 not hashed, 1 hash valid; released by the helper, acquired by the CP. */
    std::atomic<u32> ready{0};
    SpeculativeSlot() = default;
    SpeculativeSlot(const SpeculativeSlot& other)
        : start(other.start),
          length(other.length),
          hash(other.hash),
          ready(other.ready.load(std::memory_order_relaxed)) {}
  };

  void EnsureSpeculativeThread();
  void SpeculativeThreadMain();
  /** True with *out filled when the helper already fingerprinted this exact range here. */
  bool TryTakeSpeculativeHash(u32 start, u32 length, u64* out);
  void NoteSpeculativeConsumption(u32 start, u32 length);

  bool validate_speculative_frame_ = false;
  std::thread speculative_thread_;
  std::atomic<bool> speculative_stop_{false};
  /** This frame's plan (last frame's consumption order) and the order recorded for the next. */
  std::vector<SpeculativeSlot> speculative_plan_;
  std::vector<std::pair<u32, u32>> speculative_order_next_;
  IPhysicalMemory* speculative_memory_ = nullptr;
  std::atomic<u32> speculative_cp_index_{0};
  std::atomic<u32> speculative_worker_index_{0};
  /** Raised for the helper's active window; it parks while clear. */
  std::atomic<bool> speculative_active_{false};
  /** Set by the helper while parked, so the CP can rewrite the plan safely. */
  std::atomic<bool> speculative_parked_{true};

  /** One bit per 4 KB page any resolve ever wrote. */
  std::vector<u64> resolve_pages_;
};

}  // namespace rex::gpu::vulkan
