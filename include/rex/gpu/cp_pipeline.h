/**
 * @file        rex/gpu/cp_pipeline.h
 * @brief       Single-producer/single-consumer command ring for the two-stage
 *              command processor.
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

#include <rex/chrono.h>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#define REX_CP_PAUSE() _mm_pause()
#elif defined(__aarch64__) || defined(__arm__)
#define REX_CP_PAUSE() __asm__ __volatile__("yield" ::: "memory")
#else
#define REX_CP_PAUSE() ((void)0)
#endif

namespace rex::gpu::cp_pipeline {

// Command opcodes carried across the parse/issue boundary. The stream is a flat
// array of 32-bit words: one opcode word followed by that opcode's payload, in
// exactly the order the parse stage decoded the packets. Ordering is the whole
// point - a resolve reached from inside IssueDraw, a shader load and a swap all
// have to land between the same two draws they landed between on one thread.
enum Cmd : uint32_t {
  kCmdRegRun = 1,    // [start][count][values...]  (one coalesced run)
  kCmdDraw,          // [prim_type][index_count][flags] [fmt][endian][cnt][base][len]
                     // [marker_valid][marker_ordinal][marker_prim][marker_base][marker_count]
                     // [packet_viz_query_condition]
  kCmdLoadShader,    // [shader_type][guest_address][dword_count][inline] [dwords...]
  kCmdSwap,          // [frontbuffer_ptr][width][height]
  kCmdPrimaryEnd,    // -
  kCmdGammaRamp,     // [which]  (0 = 256-entry table, 1 = PWL)
  kCmdScratchWrite,  // [mem_addr][value]  (stored byte-swapped)
  kCmdMemStore,      // [mem_addr][dword]  (stored exactly as given)
};

// Word counts of the fixed-size commands, so producers reserve exactly.
inline constexpr uint32_t kDrawWords = 1 + 14;
inline constexpr uint32_t kSwapWords = 1 + 3;
inline constexpr uint32_t kPrimaryEndWords = 1;
inline constexpr uint32_t kGammaRampWords = 1 + 1;
inline constexpr uint32_t kScratchWriteWords = 1 + 2;
inline constexpr uint32_t kMemStoreWords = 1 + 2;
inline constexpr uint32_t kLoadShaderWords = 1 + 4;
inline constexpr uint32_t kRegRunHeaderWords = 1 + 2;

// Spin-then-park.
//
// D38 died on a spinning consumer: 2,665 per-item handoffs a frame forced a
// worker that never slept, which cost +43% process CPU, and the 15 W package
// cap took back 70% of the saving. So the consumer here parks. It spins first
// only for the one window where the wait is short and predictable: right after
// a drain, where the producer is a packet or two away from publishing again.
// Both spins are cvar-tunable in microseconds precisely so that trade can be
// measured rather than asserted.
struct SpinBudget {
  uint64_t ticks = 0;

  static SpinBudget FromMicroseconds(uint32_t us) {
    SpinBudget b;
    b.ticks = uint64_t(us) * rex::Clock::GetHostTickFrequency() / 1000000u;
    return b;
  }
};

// Lock-free SPSC ring of 32-bit words with a parked fallback in both
// directions. `write_local_` and `read_local_` are touched only by their own
// side; the two published counters are the only shared state on the fast path,
// and each is written by exactly one thread.
class Ring {
 public:
  void Init(uint32_t log2_words) {
    words_.assign(size_t(1) << log2_words, 0);
    mask_ = uint32_t((size_t(1) << log2_words) - 1);
    capacity_ = uint32_t(size_t(1) << log2_words);
    Reset();
  }

  void Reset() {
    write_local_ = 0;
    read_local_ = 0;
    read_consumed_cache_ = 0;
    write_published_cache_ = 0;
    read_consumed_local_ = 0;
    write_published_.store(0, std::memory_order_relaxed);
    read_consumed_.store(0, std::memory_order_relaxed);
    stop_.store(false, std::memory_order_relaxed);
    consumer_parked_.store(false, std::memory_order_relaxed);
    producer_waiting_.store(false, std::memory_order_relaxed);
    consumer_parks_.store(0, std::memory_order_relaxed);
    producer_parks_ = 0;
    consumer_wait_ticks_.store(0, std::memory_order_relaxed);
    producer_wait_ticks_ = 0;
    publishes_ = 0;
  }

  uint32_t capacity() const { return capacity_; }

  void set_spins(uint32_t consumer_spin_us, uint32_t producer_spin_us) {
    consumer_spin_ = SpinBudget::FromMicroseconds(consumer_spin_us);
    producer_spin_ = SpinBudget::FromMicroseconds(producer_spin_us);
    // The post-early-wake spin only ever covers the work the consumer had left
    // when it woke us, so it is bounded by that window and not by the queue.
    // Kept short: on a 15 W part a spinning core is taken out of the GPU's
    // budget, which is how D38 gave back 70% of its saving.
    drain_spin_ = SpinBudget::FromMicroseconds(producer_spin_us + drain_spin_extra_us_);
  }

  void set_early_wake_words(uint32_t words) { early_wake_words_ = words; }
  void set_drain_spin_extra_us(uint32_t us) { drain_spin_extra_us_ = us; }

  // ---- producer ------------------------------------------------------------

  // Free words available to the producer without overtaking the consumer.
  //
  // Against the *cached* consumer cursor. Reading the real one is a load of a
  // line the other core owns, and this is called once per register run - about
  // 28,000 times a frame on this title, which measured as a millisecond of
  // pure coherence traffic. The cache is only ever stale in the safe
  // direction: it under-reports free space, so a refresh is needed exactly
  // when the cheap answer says there is no room.
  uint64_t producer_free() const { return capacity_ - (write_local_ - read_consumed_cache_); }

  uint64_t producer_free_refresh() {
    read_consumed_cache_ = read_consumed_.load(std::memory_order_acquire);
    return producer_free();
  }

  // Blocks until `words` free slots exist. Publishes first, so the consumer can
  // always make the space it is being waited on for.
  void Reserve(uint32_t words) {
    if (producer_free() >= words || producer_free_refresh() >= words) {
      return;
    }
    Publish();
    const uint64_t spin_end = rex::Clock::GetHostTickCount() + producer_spin_.ticks;
    while (producer_free_refresh() < words) {
      if (rex::Clock::GetHostTickCount() >= spin_end) {
        break;
      }
      REX_CP_PAUSE();
    }
    if (producer_free() >= words) {
      return;
    }
    const uint64_t wait_start = rex::Clock::GetHostTickCount();
    {
      std::unique_lock<std::mutex> lock(mutex_);
      producer_waiting_.store(true, std::memory_order_seq_cst);
      ++producer_parks_;
      space_cv_.wait(lock, [&] {
        return producer_free_refresh() >= words || stop_.load(std::memory_order_acquire);
      });
      producer_waiting_.store(false, std::memory_order_seq_cst);
    }
    producer_wait_ticks_ += rex::Clock::GetHostTickCount() - wait_start;
  }

  void Put(uint32_t value) { words_[uint32_t(write_local_++) & mask_] = value; }

  void PutBlock(const uint32_t* src, uint32_t count) {
    uint32_t offset = uint32_t(write_local_) & mask_;
    uint32_t first = count;
    if (offset + count > capacity_) {
      first = capacity_ - offset;
    }
    std::memcpy(words_.data() + offset, src, size_t(first) * sizeof(uint32_t));
    if (first != count) {
      std::memcpy(words_.data(), src + first, size_t(count - first) * sizeof(uint32_t));
    }
    write_local_ += count;
  }

  uint64_t write_cursor() const { return write_local_; }

  // Overwrites an already-written word. Only ever used to patch a command's
  // own length header after its body has been emitted, and only before the
  // publish that makes the command visible.
  void PokeAt(uint64_t position, uint32_t value) { words_[uint32_t(position) & mask_] = value; }

  void Publish() {
    if (write_published_.load(std::memory_order_relaxed) == write_local_) {
      return;
    }
    write_published_.store(write_local_, std::memory_order_seq_cst);
    ++publishes_;
    if (consumer_parked_.load(std::memory_order_seq_cst)) {
      std::lock_guard<std::mutex> lock(mutex_);
      work_cv_.notify_one();
    }
  }

  // Publish everything and block until the consumer has executed all of it.
  // This is the drain: every packet that observes GPU progress takes it.
  //
  // Waking is in two phases, and the second is the whole point. A futex wake on
  // this machine costs about 12 us, and a drain that ends with one leaves the
  // issue stage with nothing to do for that whole window plus however long the
  // parse stage then takes to produce the next batch. Measured at 74 drains a
  // frame that was 1.3 ms of pure issue-stage idle. So the consumer wakes the
  // producer *early* - while it still has `early_wake_words_` of work left -
  // and the producer spends that window spinning rather than sleeping, ready to
  // publish the moment the queue empties. The spin is bounded by the same
  // window, so getting the estimate wrong costs a little idle, never a hang.
  void Drain() {
    Publish();
    read_consumed_cache_ = read_consumed_.load(std::memory_order_acquire);
    if (read_consumed_cache_ == write_local_) {
      return;
    }
    const uint64_t wait_start = rex::Clock::GetHostTickCount();

    if (write_local_ - read_consumed_cache_ > early_wake_words_) {
      std::unique_lock<std::mutex> lock(mutex_);
      producer_waiting_.store(true, std::memory_order_seq_cst);
      ++producer_parks_;
      space_cv_.wait(lock, [&] {
        read_consumed_cache_ = read_consumed_.load(std::memory_order_acquire);
        return write_local_ - read_consumed_cache_ <= early_wake_words_ ||
               stop_.load(std::memory_order_acquire);
      });
      producer_waiting_.store(false, std::memory_order_seq_cst);
    }

    const uint64_t spin_end = rex::Clock::GetHostTickCount() + drain_spin_.ticks;
    while ((read_consumed_cache_ = read_consumed_.load(std::memory_order_acquire)) !=
           write_local_) {
      if (stop_.load(std::memory_order_acquire) || rex::Clock::GetHostTickCount() >= spin_end) {
        break;
      }
      REX_CP_PAUSE();
    }
    if (read_consumed_cache_ != write_local_) {
      std::unique_lock<std::mutex> lock(mutex_);
      producer_waiting_.store(true, std::memory_order_seq_cst);
      ++producer_parks_;
      space_cv_.wait(lock, [&] {
        read_consumed_cache_ = read_consumed_.load(std::memory_order_acquire);
        return read_consumed_cache_ == write_local_ || stop_.load(std::memory_order_acquire);
      });
      producer_waiting_.store(false, std::memory_order_seq_cst);
    }
    producer_wait_ticks_ += rex::Clock::GetHostTickCount() - wait_start;
  }

  // ---- consumer ------------------------------------------------------------

  // The same argument in the other direction: the consumer runs this once per
  // command, so it reads its own cached copy of the producer cursor and only
  // touches the shared one when the cache says the queue is empty.
  uint64_t consumer_available() {
    if (write_published_cache_ == read_local_) {
      write_published_cache_ = write_published_.load(std::memory_order_acquire);
    }
    return write_published_cache_ - read_local_;
  }

  // Returns false only when the ring has been stopped and fully consumed.
  bool WaitForWork() {
    if (consumer_available()) {
      return true;
    }
    const uint64_t wait_start = rex::Clock::GetHostTickCount();
    const uint64_t spin_end = wait_start + consumer_spin_.ticks;
    while (!consumer_available()) {
      if (stop_.load(std::memory_order_acquire)) {
        break;
      }
      if (rex::Clock::GetHostTickCount() >= spin_end) {
        break;
      }
      REX_CP_PAUSE();
    }
    if (!consumer_available() && !stop_.load(std::memory_order_acquire)) {
      std::unique_lock<std::mutex> lock(mutex_);
      consumer_parked_.store(true, std::memory_order_seq_cst);
      consumer_parks_.fetch_add(1, std::memory_order_relaxed);
      work_cv_.wait(lock,
                    [&] { return consumer_available() || stop_.load(std::memory_order_acquire); });
      consumer_parked_.store(false, std::memory_order_seq_cst);
    }
    consumer_wait_ticks_.fetch_add(rex::Clock::GetHostTickCount() - wait_start,
                                   std::memory_order_relaxed);
    return consumer_available() != 0;
  }

  uint32_t Get() { return words_[uint32_t(read_local_++) & mask_]; }

  void GetBlock(uint32_t* dst, uint32_t count) {
    uint32_t offset = uint32_t(read_local_) & mask_;
    uint32_t first = count;
    if (offset + count > capacity_) {
      first = capacity_ - offset;
    }
    std::memcpy(dst, words_.data() + offset, size_t(first) * sizeof(uint32_t));
    if (first != count) {
      std::memcpy(dst + first, words_.data(), size_t(count - first) * sizeof(uint32_t));
    }
    read_local_ += count;
  }

  // Returns a pointer to `count` contiguous words at the read cursor, or
  // nullptr if the run wraps. Used to apply register runs without a bounce
  // buffer, which is the whole per-draw boundary cost.
  const uint32_t* GetContiguous(uint32_t count) {
    uint32_t offset = uint32_t(read_local_) & mask_;
    if (offset + count > capacity_) {
      return nullptr;
    }
    const uint32_t* p = words_.data() + offset;
    read_local_ += count;
    return p;
  }

  void Consumed() {
    if (read_consumed_.load(std::memory_order_relaxed) == read_local_) {
      return;
    }
    read_consumed_local_ = read_local_;
    read_consumed_.store(read_local_, std::memory_order_seq_cst);
    if (producer_waiting_.load(std::memory_order_seq_cst)) {
      std::lock_guard<std::mutex> lock(mutex_);
      space_cv_.notify_one();
    }
  }

  // Called once per draw. Publishes consumption when the producer could be
  // waiting on it: either it needs the space, or it is drain-waiting and the
  // end is close enough that it should be spinning by now. Both tests are
  // against cursors this thread owns, so the common case touches no shared
  // line at all.
  void MaybeConsumed() {
    const uint64_t remaining = write_published_cache_ - read_local_;
    if (remaining <= early_wake_words_ || read_local_ - read_consumed_local_ >= (capacity_ >> 2)) {
      Consumed();
    }
  }

  // ---- lifecycle -----------------------------------------------------------

  void Stop() {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_.store(true, std::memory_order_release);
    work_cv_.notify_all();
    space_cv_.notify_all();
  }

  bool stopped() const { return stop_.load(std::memory_order_acquire); }

  // ---- engagement ----------------------------------------------------------

  uint64_t consumer_parks() const { return consumer_parks_.load(std::memory_order_relaxed); }
  uint64_t producer_parks() const { return producer_parks_; }
  uint64_t consumer_wait_ticks() const {
    return consumer_wait_ticks_.load(std::memory_order_relaxed);
  }
  uint64_t producer_wait_ticks() const { return producer_wait_ticks_; }
  uint64_t publishes() const { return publishes_; }

  void ResetStats() {
    consumer_parks_.store(0, std::memory_order_relaxed);
    producer_parks_ = 0;
    consumer_wait_ticks_.store(0, std::memory_order_relaxed);
    producer_wait_ticks_ = 0;
    publishes_ = 0;
  }

 private:
  std::vector<uint32_t> words_;
  uint32_t mask_ = 0;
  uint32_t capacity_ = 0;

  // Producer-private and consumer-private cursors. Never read by the other
  // side; the published counters below are the boundary.
  alignas(64) uint64_t write_local_ = 0;
  uint64_t read_consumed_cache_ = 0;
  alignas(64) uint64_t read_local_ = 0;
  uint64_t write_published_cache_ = 0;
  uint64_t read_consumed_local_ = 0;

  alignas(64) std::atomic<uint64_t> write_published_{0};
  alignas(64) std::atomic<uint64_t> read_consumed_{0};

  alignas(64) std::atomic<bool> stop_{false};
  std::atomic<bool> consumer_parked_{false};
  std::atomic<bool> producer_waiting_{false};

  std::mutex mutex_;
  std::condition_variable work_cv_;
  std::condition_variable space_cv_;

  SpinBudget consumer_spin_;
  SpinBudget producer_spin_;
  SpinBudget drain_spin_;
  uint32_t early_wake_words_ = 512;
  uint32_t drain_spin_extra_us_ = 30;

  // Consumer-written; read and reset by the parse thread at the frame report,
  // which is immediately after a drain. Relaxed atomics rather than plain
  // integers so that read is defined behaviour, not merely benign.
  std::atomic<uint64_t> consumer_parks_{0};
  std::atomic<uint64_t> consumer_wait_ticks_{0};
  uint64_t producer_parks_ = 0;
  uint64_t producer_wait_ticks_ = 0;
  uint64_t publishes_ = 0;
};

// Per-draw register delta.
//
// The issue stage owns its own RegisterFile; the parse stage writes its own and
// hands over only what changed since the previous draw. Registers are recorded
// as written ranges plus a dirty bitmap: the ranges bound the work, the bitmap
// deduplicates it, so a constant block rewritten three times between two draws
// crosses the boundary once. Emission clears the bitmap as it walks, which
// costs nothing extra and leaves the tracker ready for the next draw.
//
// Both halves are word-at-a-time. Marking a 128-register constant block sets
// two whole bitmap words and two partial ones rather than 128 bits, and
// emission scans the same words for set bits rather than testing each register.
// The parse stage pays this on every register the title writes, which on this
// title is the bulk of `cp_packet_non_draw_us`, so per-register work here comes
// straight back out of the prize.
//
// Runs are merged across gaps of up to `merge_gap` clean registers. A clean
// register holds the same value on both sides by construction - the issue file
// received it with an earlier delta - so copying one is always safe, and one
// wider memcpy beats two narrow ones well past the point where the extra bytes
// stop being free.
class DeltaTracker {
 public:
  void Init(uint32_t register_count) {
    register_count_ = register_count;
    words_ = (register_count + 63) / 64;
    dirty_.assign(words_ + 1, 0);
    Reset();
  }

  void set_merge_gap(uint32_t gap) { merge_gap_ = gap; }

  bool empty() const { return min_word_ > max_word_; }

  void NoteRange(uint32_t start, uint32_t count) {
    if (!count || start >= register_count_) {
      return;
    }
    if (uint64_t(start) + count > register_count_) {
      count = register_count_ - start;
    }
    MarkBits(start, count);
  }

  void NoteOne(uint32_t reg) {
    if (reg >= register_count_) {
      return;
    }
    const uint32_t w = reg >> 6;
    dirty_[w] |= UINT64_C(1) << (reg & 63);
    if (w < min_word_)
      min_word_ = w;
    if (w > max_word_)
      max_word_ = w;
  }

  // Emits every dirty register exactly once, in ascending order, coalesced into
  // runs across gaps of at most `merge_gap` clean registers.
  //
  // This scans the bitmap between the lowest and highest dirty word rather than
  // walking the ranges that were recorded, and that is the whole point: the
  // registers one draw touches arrive as about ten separate writes scattered
  // across the control, fetch-constant and float-constant regions, and merging
  // only inside each recorded range - which is what a range walk can do - never
  // merges anything. Ten narrow memcpys per draw at 2,700 draws a frame is
  // 28,000 calls; the scan costs a couple of hundred word reads and lets one
  // memcpy replace several.
  //
  // Copying a clean register inside a merged gap is always safe: the issue
  // stage already holds the same value, because it received it with an earlier
  // delta or with the initial copy.
  template <typename EmitRun>
  void Emit(EmitRun&& emit) {
    run_count_ = 0;
    emitted_ = 0;
    if (min_word_ > max_word_) {
      return;
    }
    const uint32_t first_word = min_word_;
    const uint32_t last_word = max_word_;
    uint32_t run_start = 0;
    uint32_t run_end = 0;
    bool in_run = false;
    for (uint32_t w = first_word; w <= last_word; ++w) {
      uint64_t word = dirty_[w];
      if (!word) {
        continue;
      }
      dirty_[w] = 0;
      const uint32_t base = w << 6;
      do {
        const uint32_t bit = uint32_t(CountTrailingZeros(word));
        word &= word - 1;
        const uint32_t reg = base + bit;
        if (in_run && reg - run_end <= merge_gap_) {
          run_end = reg + 1;
        } else {
          if (in_run) {
            emit(run_start, run_end - run_start);
            ++run_count_;
            emitted_ += run_end - run_start;
          }
          run_start = reg;
          run_end = reg + 1;
          in_run = true;
        }
      } while (word);
    }
    if (in_run) {
      emit(run_start, run_end - run_start);
      ++run_count_;
      emitted_ += run_end - run_start;
    }
    Reset();
  }

  void Clear() {
    if (min_word_ <= max_word_) {
      std::memset(dirty_.data() + min_word_, 0,
                  size_t(max_word_ - min_word_ + 1) * sizeof(uint64_t));
    }
    Reset();
  }

  uint32_t last_run_count() const { return run_count_; }
  uint32_t last_emitted() const { return emitted_; }

 private:
  void Reset() {
    min_word_ = words_ ? words_ : 1;
    max_word_ = 0;
  }

  static uint32_t CountTrailingZeros(uint64_t v) {
#if defined(__GNUC__) || defined(__clang__)
    return uint32_t(__builtin_ctzll(v));
#else
    uint32_t n = 0;
    while (!(v & 1)) {
      v >>= 1;
      ++n;
    }
    return n;
#endif
  }

  void MarkBits(uint32_t start, uint32_t count) {
    const uint32_t end = start + count;  // exclusive
    const uint32_t first_word = start >> 6;
    const uint32_t last_word = (end - 1) >> 6;
    if (first_word < min_word_)
      min_word_ = first_word;
    if (last_word > max_word_)
      max_word_ = last_word;
    if (first_word == last_word) {
      dirty_[first_word] |= (count == 64 ? UINT64_MAX : ((UINT64_C(1) << count) - 1))
                            << (start & 63);
      return;
    }
    dirty_[first_word] |= UINT64_MAX << (start & 63);
    for (uint32_t w = first_word + 1; w < last_word; ++w) {
      dirty_[w] = UINT64_MAX;
    }
    const uint32_t last_bit = (end - 1) & 63;
    dirty_[last_word] |= last_bit == 63 ? UINT64_MAX : ((UINT64_C(1) << (last_bit + 1)) - 1);
  }

  uint32_t register_count_ = 0;
  uint32_t words_ = 0;
  uint32_t merge_gap_ = 32;
  uint32_t min_word_ = 1;
  uint32_t max_word_ = 0;
  std::vector<uint64_t> dirty_;
  uint32_t run_count_ = 0;
  uint32_t emitted_ = 0;
};

}  // namespace rex::gpu::cp_pipeline
