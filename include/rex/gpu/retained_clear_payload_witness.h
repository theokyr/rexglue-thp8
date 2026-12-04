/**
 * @file        rex/gpu/retained_clear_payload_witness.h
 * @brief       Retained clear payload witness and census (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>

namespace rex::gpu {

// CP-thread-confined evidence of exact SDK staging copies for audited clears.
// Callers must validate the clear's shader/fetch/layout and provide trusted
// buffer-generation and exact per-window GPU-page write identities. No guest
// memory reads, residency hashes, SDK entry pointers, allocations or GPU calls.
class RetainedClearPayloadWitness {
 public:
  static constexpr uint32_t kCapacity = 64;
  static constexpr uint32_t kMaximumCapacity = 256;
  static constexpr uint32_t kPayloadBytes = 84;
  static constexpr uint32_t kBufferBytes = 0x20000000;

  enum class MissingPublication : uint32_t {
    kNeverObservedCopy,
    kPartialBeforePublication,
    kPartialAfterPublication,
    kPriorPageInvalidation,
    kFailedUpload,
    kProtocolInvalidation,
    kUnknown,
    kCount,
  };
  enum class ClearReason : uint32_t {
    kExplicit,
    kBufferBind,
    kBufferInvalidation,
    kCacheReset,
    kFeatureChange,
    kFailedUpload,
    kCount,
  };
  // CP-thread cumulative event counts while enabled, not a presentation or
  // unique-draw count. Reading a snapshot neither clears nor changes it.
  // Each NoPublication read contributes to exactly one subreason until any
  // counter saturates; saturated snapshots must not be used for ratios/deltas.
  // Evictions and resets are aggregate events, never individual miss causes.
  struct Census {
    bool enabled = false, saturated = false;
    uint64_t no_publication = 0;
    std::array<uint64_t, uint32_t(MissingPublication::kCount)> missing{};
    uint64_t registration_new = 0, registration_reused = 0;
    uint64_t eviction_occupied = 0, eviction_published = 0;
    uint64_t uploads_started = 0, publications_complete = 0;
    uint64_t publications_partial = 0, protocol_invalidations = 0;
    uint64_t page_invalidations = 0;
    uint64_t miss_partial_1_63 = 0, miss_partial_64 = 0, miss_partial_65_83 = 0;
    uint64_t clears = 0;
    std::array<uint64_t, uint32_t(ClearReason::kCount)> clear_reasons{};
    bool operator==(const Census&) const = default;
  };
  // Public only to let the unit test exercise saturation without 2^64 events.
  static void SaturatingIncrement(uint64_t& value, bool& saturated) noexcept {
    if (value == std::numeric_limits<uint64_t>::max())
      saturated = true;
    else
      ++value;
  }
  void SetCensusEnabled(bool enabled) noexcept {
    if (!enabled)
      SetHistoryEnabled(false);
    if (enabled && !census_.enabled) {
      // No history is invented for invalid slots observed before the census.
      for (uint32_t i = 0; i < active_capacity_; ++i) {
        auto& slot = slots_[i];
        if (slot.handle.registration && !slot.valid)
          slot.missing = MissingPublication::kUnknown;
      }
    }
    census_.enabled = enabled;
  }
  Census census() const noexcept { return census_; }

  // Dense scans only. Sparse operations never enter this legacy full-span
  // counter stream, including after an indexed-to-dense mode transition.
  struct CapacityCensus {
    bool enabled = false, saturated = false;
    uint32_t active_capacity = kCapacity;
    uint64_t capacity_changes = 0;
    uint64_t registration_calls = 0, registration_slots = 0;
    uint64_t upload_prepare_calls = 0, upload_prepare_slots = 0;
    uint64_t copy_scan_calls = 0, copy_scan_slots = 0;
    uint64_t upload_finish_calls = 0, upload_finish_slots = 0;
    bool operator==(const CapacityCensus&) const = default;
  };
  static void SaturatingAdd(uint64_t& value, uint64_t count, bool& saturated) noexcept {
    if (count > std::numeric_limits<uint64_t>::max() - value) {
      value = std::numeric_limits<uint64_t>::max();
      saturated = true;
    } else
      value += count;
  }
  uint32_t active_capacity() const noexcept { return active_capacity_; }
  void SetCapacity256(bool enabled) noexcept {
    const uint32_t capacity = enabled ? kMaximumCapacity : kCapacity;
    if (capacity == active_capacity_)
      return;
    // The experiment changes registration lifetime, never restores retired
    // payload. Explicit changes retire all old handles and pending uploads.
    Clear(ClearReason::kFeatureChange);
    if (indexed_uploads_ && capacity != kMaximumCapacity) {
      if (census_.enabled)
        SaturatingAdd(indexed_census_.mode_changes, 1, indexed_census_.saturated);
      indexed_uploads_ = false;
    }
    active_capacity_ = capacity;
    CountCapacity(capacity_census_.capacity_changes, 1);
  }
  CapacityCensus capacity_census() const noexcept {
    auto result = capacity_census_;
    result.enabled = census_.enabled;
    result.active_capacity = active_capacity_;
    return result;
  }

  // Separately cumulative sparse work units, not timings or complete CP work.
  // Candidate visits exclude the terminating base>=end probe; lookup counts
  // only binary-search comparisons. Index moves count shifted array entries.
  // Registration validation visits include occupied-slot and sorted-ID checks.
  struct IndexedCensus {
    bool enabled = false, saturated = false;
    uint64_t mode_changes = 0, registration_calls = 0, registration_slots = 0;
    uint64_t begin_calls = 0, copy_calls = 0, lookup_comparisons = 0;
    uint64_t candidate_visits = 0, first_touches = 0;
    uint64_t finish_calls = 0, finish_visits = 0, page_queries = 0;
    uint64_t index_updates = 0, index_validation_slots = 0, index_moves = 0;
    uint64_t invariant_failures = 0, global_invalidations = 0, lifecycle_resets = 0;
    bool operator==(const IndexedCensus&) const = default;
  };
  bool indexed_uploads() const noexcept { return indexed_uploads_; }
  void SetIndexedUploads(bool enabled) noexcept {
    enabled &= active_capacity_ == kMaximumCapacity;
    if (enabled == indexed_uploads_)
      return;
    Clear(ClearReason::kFeatureChange);
    if (census_.enabled)
      SaturatingAdd(indexed_census_.mode_changes, 1, indexed_census_.saturated);
    indexed_uploads_ = enabled;
  }
  IndexedCensus indexed_census() const noexcept {
    auto result = indexed_census_;
    result.enabled = indexed_uploads_ && census_.enabled;
    return result;
  }

  static constexpr uint32_t kHistoryCapacity = 2048;
  enum class HistoryOrigin : uint32_t {
    kEvictedRevisit,
    kNoHistoryUnknown,
    kOverflowUnknown,
    kRetiredUnknown,
    kCount,
  };
  // Diagnostic CURRENT-registration lineage only. Absence never proves cold
  // first use. Valid bits at eviction are not page freshness or GPU completion.
  // All counters are cumulative events; entries is a bounded current gauge.
  struct HistoryCensus {
    bool enabled = false, saturated = false;
    uint32_t entries = 0;
    uint64_t no_publication = 0, never_copy = 0;
    std::array<uint64_t, uint32_t(HistoryOrigin::kCount)> missing{}, never{};
    uint64_t revisit_former_valid = 0, revisit_former_invalid = 0;
    uint64_t former_page_equal = 0, former_page_different = 0, former_page_unknown = 0;
    uint64_t records_inserted = 0, records_updated = 0, records_overwritten = 0;
    uint64_t retirements = 0, records_retired = 0;
    bool operator==(const HistoryCensus&) const = default;
  };
  void SetHistoryEnabled(bool enabled) noexcept {
    enabled &= census_.enabled;
    if (enabled == history_census_.enabled)
      return;
    // Retire copied lineages too: a toggle must not invent observation history.
    history_census_.enabled = true;
    RetireHistory(history_ever_enabled_);
    history_ever_enabled_ = true;
    history_census_.enabled = enabled;
  }
  HistoryCensus history_census() const noexcept { return history_census_; }

  struct Key {
    uint64_t buffer_generation = 0;
    uint32_t base = 0;
    // Exact original physical-fetch descriptor, not a binding-array index.
    uint32_t descriptor_0 = 0, descriptor_1 = 0;
    bool operator==(const Key&) const = default;
  };
  struct Handle {
    uint64_t buffer_generation = 0, registration = 0;
    uint32_t slot = kMaximumCapacity;
    bool operator==(const Handle&) const = default;
  };
  struct DrawToken {
    uint64_t buffer_generation = 0, serial = 0;
    bool operator==(const DrawToken&) const = default;
  };
  struct Snapshot {
    Key key{};
    Handle registration{};
    DrawToken current_draw{};
    // Original successful staging transaction, NEVER relabelled as this draw.
    uint64_t upload_serial = 0, upload_draw_serial = 0, page_write_sequence = 0;
    std::array<uint8_t, kPayloadBytes> bytes{};
  };

  bool bound() const noexcept { return bound_; }

  // Generations strictly increase across actual buffer lifetimes. Reusing a
  // VkBuffer handle or restarting a counter is not a new trusted generation.
  bool BindBuffer(uint64_t generation) noexcept {
    if (!generation || generation <= generation_) {
      InvalidateBuffer();
      return false;
    }
    Clear(ClearReason::kBufferBind);
    generation_ = generation;
    bound_ = true;
    last_registration_ = last_upload_ = last_draw_ = 0;
    return true;
  }
  void InvalidateBuffer() noexcept {
    Clear(ClearReason::kBufferInvalidation);
    bound_ = false;
  }
  // Retire registrations but do not recycle their identities in this lifetime.
  void Clear(ClearReason reason = ClearReason::kExplicit) noexcept {
    CountIndexed(indexed_census_.lifecycle_resets, 1);
    sorted_count_ = touched_count_ = 0;
    if (history_census_.enabled)
      RetireHistory();
    Count(census_.clears);
    Count(census_.clear_reasons[uint32_t(reason) < uint32_t(ClearReason::kCount)
                                    ? uint32_t(reason)
                                    : uint32_t(ClearReason::kExplicit)]);
    for (uint32_t i = 0; i < active_capacity_; ++i)
      slots_[i] = {};
    next_eviction_ = 0;
    upload_active_ = false;
    active_draw_ = {};
  }

  Handle Register(const Key& key) noexcept {
    if (!bound_ || upload_active_ || key.buffer_generation != generation_ ||
        !RangeValid(key.base, kPayloadBytes))
      return {};
    for (uint32_t i = 0; i < active_capacity_; ++i) {
      if (slots_[i].handle.registration && slots_[i].key == key) {
        if (!indexed_uploads_)
          CountCapacityScan(capacity_census_.registration_calls,
                            capacity_census_.registration_slots, i + 1);
        CountIndexed(indexed_census_.registration_calls, 1);
        CountIndexed(indexed_census_.registration_slots, i + 1);
        Count(census_.registration_reused);
        return slots_[i].handle;
      }
    }
    if (!indexed_uploads_)
      CountCapacityScan(capacity_census_.registration_calls, capacity_census_.registration_slots,
                        active_capacity_);
    CountIndexed(indexed_census_.registration_calls, 1);
    CountIndexed(indexed_census_.registration_slots, active_capacity_);
    if (last_registration_ == std::numeric_limits<uint64_t>::max()) {
      InvalidateBuffer();
      return {};
    }
    const uint32_t index = next_eviction_;
    next_eviction_ = (next_eviction_ + 1) % active_capacity_;
    Slot& slot = slots_[index];
    if (indexed_uploads_ && slot.handle.registration && !RemoveSortedSlot(index)) {
      IndexedInvariantFailure();
      return {};
    }
    HistoryLineage lineage{};
    if (history_census_.enabled) {
      // Read incoming lineage before retiring the victim: insertion may
      // overwrite exactly the record we need. Copy values, never pointers.
      bool found = false;
      for (uint32_t i = 0; i < history_census_.entries; ++i) {
        if (history_[i].key == key) {
          lineage = {HistoryOrigin::kEvictedRevisit, history_[i].page_sequence, history_[i].valid};
          found = true;
          break;
        }
      }
      if (slot.handle.registration)
        RecordEviction(slot);
      if (!found)
        lineage.origin = history_overflowed_ ? HistoryOrigin::kOverflowUnknown
                         : history_retired_  ? HistoryOrigin::kRetiredUnknown
                                             : HistoryOrigin::kNoHistoryUnknown;
    }
    Count(census_.registration_new);
    if (slot.handle.registration)
      Count(census_.eviction_occupied);
    if (slot.valid)
      Count(census_.eviction_published);
    slot = {};
    slot.key = key;
    slot.history = lineage;
    slot.handle = {generation_, ++last_registration_, index};
    if (indexed_uploads_) {
      if (!InsertSortedSlot(index) || !ValidateSortedSlots()) {
        IndexedInvariantFailure();
        return {};
      }
      CountIndexed(indexed_census_.index_updates, 1);
    }
    return slot.handle;
  }

  // Enumerate exact registered windows for caller-side MaxWriteSeq queries.
  bool Window(uint32_t index, Key* key, Handle* handle) const noexcept {
    if (key)
      *key = {};
    if (handle)
      *handle = {};
    if (!bound_ || !key || !handle || index >= active_capacity_ ||
        !slots_[index].handle.registration)
      return false;
    *key = slots_[index].key;
    *handle = slots_[index].handle;
    return true;
  }

  bool BeginUpload(uint64_t serial) noexcept {
    if (!bound_ || upload_active_ || !serial || serial <= last_upload_) {
      InvalidatePublications();
      upload_active_ = false;
      return false;
    }
    last_upload_ = serial;
    upload_draw_serial_ = active_draw_.serial;
    upload_active_ = true;
    Count(census_.uploads_started);
    if (indexed_uploads_) {
      touched_count_ = 0;
      CountIndexed(indexed_census_.begin_calls, 1);
      return true;
    }
    CountCapacityScan(capacity_census_.upload_prepare_calls, capacity_census_.upload_prepare_slots,
                      active_capacity_);
    for (uint32_t i = 0; i < active_capacity_; ++i) {
      auto& slot = slots_[i];
      slot.touched = false;
      slot.pending = {};
      slot.coverage = {};
    }
    return true;
  }

  // Feed only bytes already copied into a real staging mapping. Arbitrarily
  // large upload chunks may overlap a registered interior 84-byte window.
  bool ObserveCopiedBytes(uint32_t destination, const uint8_t* staged, uint32_t length) noexcept {
    if (!bound_ || !upload_active_ || !RangeValid(destination, length) ||
        (length && (!staged || reinterpret_cast<uintptr_t>(staged) >
                                   std::numeric_limits<uintptr_t>::max() - length))) {
      InvalidatePublications();
      upload_active_ = false;
      return false;
    }
    if (!length)
      return true;
    if (indexed_uploads_)
      return ObserveIndexedCopy(destination, staged, length);
    const uint32_t end = destination + length;
    CountCapacityScan(capacity_census_.copy_scan_calls, capacity_census_.copy_scan_slots,
                      active_capacity_);
    for (uint32_t i = 0; i < active_capacity_; ++i) {
      auto& slot = slots_[i];
      if (!slot.handle.registration)
        continue;
      const uint32_t first = destination > slot.key.base ? destination : slot.key.base;
      const uint32_t slot_end = slot.key.base + kPayloadBytes;
      const uint32_t last = end < slot_end ? end : slot_end;
      if (first >= last)
        continue;
      slot.touched = true;
      slot.valid = false;
      const uint32_t offset = first - slot.key.base;
      const uint32_t count = last - first;
      std::memcpy(slot.pending.data() + offset, staged + (first - destination), count);
      for (uint32_t b = offset; b < offset + count; ++b)
        slot.coverage[b] = true;
    }
    return true;
  }

  // Sequences correspond to Window(slot)'s exact range AFTER real upload
  // stamping; never use a later residency-entry restamp/adopted hash identity.
  // Return value reports transaction success, NOT publication completeness.
  // Each window still requires complete coverage and a nonzero exact sequence;
  // ReadCurrent is the sole authority that a reusable publication exists.
  bool FinishUpload(bool success,
                    const std::array<uint64_t, kMaximumCapacity>& page_sequences) noexcept {
    if (!bound_ || !upload_active_) {
      InvalidatePublications();
      return false;
    }
    upload_active_ = false;
    const uint32_t count = indexed_uploads_ ? touched_count_ : active_capacity_;
    if (count > active_capacity_) {
      IndexedInvariantFailure();
      return false;
    }
    if (!indexed_uploads_)
      CountCapacityScan(capacity_census_.upload_finish_calls, capacity_census_.upload_finish_slots,
                        count);
    CountIndexed(indexed_census_.finish_calls, 1);
    uint32_t visited = 0;
    for (uint32_t position = 0; position < count; ++position) {
      ++visited;
      const uint32_t i = indexed_uploads_ ? touched_slots_[position] : position;
      if (indexed_uploads_ && (i >= active_capacity_ || !slots_[i].handle.registration ||
                               slots_[i].pending_upload_serial != last_upload_)) {
        CountIndexed(indexed_census_.finish_visits, visited);
        IndexedInvariantFailure();
        return false;
      }
      Slot& slot = slots_[i];
      if (!slot.touched)
        continue;
      bool complete = success && page_sequences[i] != 0;
      for (bool covered : slot.coverage)
        complete &= covered;
      if (!complete) {
        if (census_.enabled) {
          if (!success)
            slot.missing = MissingPublication::kFailedUpload;
          else if (!page_sequences[i]) {
            slot.missing = MissingPublication::kProtocolInvalidation;
            Count(census_.protocol_invalidations);
          } else {
            slot.missing = slot.upload_serial ? MissingPublication::kPartialAfterPublication
                                              : MissingPublication::kPartialBeforePublication;
            slot.partial_coverage = 0;
            for (bool covered : slot.coverage)
              slot.partial_coverage += covered ? 1u : 0u;
            Count(census_.publications_partial);
          }
        }
        continue;
      }
      slot.bytes = slot.pending;
      slot.upload_serial = last_upload_;
      slot.upload_draw_serial = upload_draw_serial_;
      slot.page_sequence = page_sequences[i];
      slot.valid = true;
      Count(census_.publications_complete);
    }
    CountIndexed(indexed_census_.finish_visits, visited);
    return success;
  }

  // CP adapter enumerates only current-transaction windows before publishing.
  // An inconsistent stored entry retires the whole witness, never skips its
  // page check. Invalid API arguments fail without yielding any window.
  uint32_t touched_window_count() const noexcept {
    return indexed_uploads_ && upload_active_ ? touched_count_ : 0;
  }
  bool TouchedWindow(uint32_t position, uint32_t* index, Key* key, Handle* handle) noexcept {
    if (index)
      *index = kMaximumCapacity;
    if (!indexed_uploads_ || !upload_active_ || !index)
      return false;
    if (touched_count_ > active_capacity_) {
      IndexedInvariantFailure();
      return false;
    }
    if (position >= touched_count_ || position >= active_capacity_)
      return false;
    const uint32_t i = touched_slots_[position];
    if (i >= active_capacity_ || slots_[i].pending_upload_serial != last_upload_ ||
        !Window(i, key, handle)) {
      IndexedInvariantFailure();
      return false;
    }
    *index = i;
    return true;
  }
  void RecordIndexedPageQueries(uint32_t count) noexcept {
    CountIndexed(indexed_census_.page_queries, count);
  }

  DrawToken BeginDraw(uint64_t serial) noexcept {
    if (!bound_ || active_draw_.serial || !serial || serial <= last_draw_) {
      active_draw_ = {};
      return {};
    }
    last_draw_ = serial;
    active_draw_ = {generation_, serial};
    return active_draw_;
  }
  bool EndDraw(DrawToken token) noexcept {
    const bool matched = token.serial && token == active_draw_;
    active_draw_ = {};
    return matched;
  }

  enum class ReadResult {
    kNotRegistered,
    kNoPublication,
    kPageSequenceChanged,
    kIdentityMismatch,
    kComplete
  };
  bool ReadCurrent(DrawToken draw, Handle handle, const Key& key, uint64_t current_page_sequence,
                   Snapshot* out, ReadResult* reason = nullptr) noexcept {
    if (reason)
      *reason = ReadResult::kIdentityMismatch;
    if (!out)
      return false;
    *out = {};
    if (!bound_ || upload_active_ || !draw.serial || draw != active_draw_ ||
        handle.slot >= active_capacity_ || !handle.registration ||
        handle.buffer_generation != generation_)
      return false;
    Slot& slot = slots_[handle.slot];
    // A stale handle cannot invalidate a newly registered occupant.
    if (slot.handle != handle) {
      if (reason)
        *reason = ReadResult::kNotRegistered;
      return false;
    }
    if (key != slot.key) {
      slot.valid = false;
      if (census_.enabled)
        slot.missing = MissingPublication::kProtocolInvalidation;
      Count(census_.protocol_invalidations);
      return false;
    }
    if (!slot.valid) {
      if (reason)
        *reason = ReadResult::kNoPublication;
      CountMissing(slot);
      CountHistoryMissing(slot, current_page_sequence);
      return false;
    }
    if (!current_page_sequence || current_page_sequence != slot.page_sequence) {
      if (reason)
        *reason = ReadResult::kPageSequenceChanged;
      slot.valid = false;
      if (census_.enabled)
        slot.missing = MissingPublication::kPriorPageInvalidation;
      Count(census_.page_invalidations);
      return false;
    }
    if (reason)
      *reason = ReadResult::kComplete;
    out->key = slot.key;
    out->registration = slot.handle;
    out->current_draw = draw;
    out->upload_serial = slot.upload_serial;
    out->upload_draw_serial = slot.upload_draw_serial;
    out->page_write_sequence = slot.page_sequence;
    out->bytes = slot.bytes;
    return true;
  }

 private:
  struct HistoryLineage {
    HistoryOrigin origin = HistoryOrigin::kNoHistoryUnknown;
    uint64_t page_sequence = 0;
    bool valid = false;
  };
  struct HistoryRecord {
    Key key{};
    uint64_t page_sequence = 0;
    bool valid = false;
  };
  // Fixed metadata storage only; no staged payload or backend pointer retained.
  static_assert(sizeof(HistoryRecord) * kHistoryCapacity <= 96 * 1024);
  struct Slot {
    Key key{};
    Handle handle{};
    std::array<uint8_t, kPayloadBytes> bytes{}, pending{};
    std::array<bool, kPayloadBytes> coverage{};
    uint64_t upload_serial = 0, upload_draw_serial = 0, page_sequence = 0;
    bool valid = false, touched = false;
    MissingPublication missing = MissingPublication::kNeverObservedCopy;
    uint32_t partial_coverage = 0;
    HistoryLineage history{};
    uint64_t pending_upload_serial = 0;
  };
  static_assert(sizeof(Slot) * kMaximumCapacity <= 128 * 1024);
  void CountHistory(uint64_t& value) noexcept {
    if (history_census_.enabled)
      SaturatingIncrement(value, history_census_.saturated);
  }
  void CountIndexed(uint64_t& value, uint64_t count) noexcept {
    if (indexed_uploads_ && census_.enabled)
      SaturatingAdd(value, count, indexed_census_.saturated);
  }
  void IndexedInvariantFailure() noexcept {
    CountIndexed(indexed_census_.invariant_failures, 1);
    Clear();
  }
  bool RemoveSortedSlot(uint32_t slot) noexcept {
    if (sorted_count_ > active_capacity_)
      return false;
    uint32_t position = 0;
    while (position < sorted_count_ && sorted_slots_[position] != slot)
      ++position;
    if (position == sorted_count_)
      return false;
    const uint32_t moves = sorted_count_ - position - 1;
    for (uint32_t i = position; i + 1 < sorted_count_; ++i)
      sorted_slots_[i] = sorted_slots_[i + 1];
    --sorted_count_;
    CountIndexed(indexed_census_.index_moves, moves);
    return true;
  }
  bool InsertSortedSlot(uint32_t slot) noexcept {
    if (sorted_count_ >= active_capacity_)
      return false;
    uint32_t position = 0;
    for (; position < sorted_count_; ++position) {
      const uint32_t other = sorted_slots_[position];
      if (other >= active_capacity_ || other == slot)
        return false;
      if (slots_[other].key.base > slots_[slot].key.base ||
          (slots_[other].key.base == slots_[slot].key.base && other > slot))
        break;
    }
    for (uint32_t i = sorted_count_; i > position; --i)
      sorted_slots_[i] = sorted_slots_[i - 1];
    CountIndexed(indexed_census_.index_moves, sorted_count_ - position);
    sorted_slots_[position] = slot;
    ++sorted_count_;
    return true;
  }
  bool ValidateSortedSlots() noexcept {
    if (sorted_count_ > active_capacity_)
      return false;
    uint32_t occupied = 0;
    for (uint32_t i = 0; i < active_capacity_; ++i)
      occupied += slots_[i].handle.registration != 0;
    CountIndexed(indexed_census_.index_validation_slots, active_capacity_);
    if (occupied != sorted_count_)
      return false;
    uint32_t visited = 0;
    bool valid = true;
    for (uint32_t p = 0; p < sorted_count_; ++p) {
      ++visited;
      const uint32_t i = sorted_slots_[p];
      if (i >= active_capacity_ || !slots_[i].handle.registration ||
          slots_[i].key.buffer_generation != generation_) {
        valid = false;
        break;
      }
      if (p) {
        const uint32_t previous = sorted_slots_[p - 1];
        if (slots_[previous].key.base > slots_[i].key.base ||
            (slots_[previous].key.base == slots_[i].key.base && previous >= i)) {
          valid = false;
          break;
        }
      }
    }
    CountIndexed(indexed_census_.index_validation_slots, visited);
    return valid;
  }
  bool ObserveIndexedCopy(uint32_t destination, const uint8_t* staged, uint32_t length) noexcept {
    const uint32_t lower = destination >= kPayloadBytes - 1 ? destination - (kPayloadBytes - 1) : 0;
    const uint32_t end = destination + length;
    uint32_t first = 0, last = sorted_count_;
    uint32_t comparisons = 0, candidates = 0, touches = 0;
    bool valid = sorted_count_ <= active_capacity_;
    while (valid && first < last) {
      const uint32_t middle = first + (last - first) / 2;
      const uint32_t i = sorted_slots_[middle];
      if (i >= active_capacity_ || !slots_[i].handle.registration) {
        valid = false;
        break;
      }
      ++comparisons;
      if (slots_[i].key.base < lower)
        first = middle + 1;
      else
        last = middle;
    }
    for (uint32_t p = first; valid && p < sorted_count_; ++p) {
      const uint32_t i = sorted_slots_[p];
      if (i >= active_capacity_ || !slots_[i].handle.registration) {
        valid = false;
        break;
      }
      auto& slot = slots_[i];
      if (slot.key.base >= end)
        break;
      ++candidates;
      const uint32_t start = destination > slot.key.base ? destination : slot.key.base;
      const uint32_t stop =
          end < slot.key.base + kPayloadBytes ? end : slot.key.base + kPayloadBytes;
      if (start >= stop) {
        valid = false;
        break;
      }
      if (slot.pending_upload_serial != last_upload_) {
        if (touched_count_ >= active_capacity_) {
          valid = false;
          break;
        }
        slot.pending_upload_serial = last_upload_;
        slot.pending = {};
        slot.coverage = {};
        slot.touched = true;
        touched_slots_[touched_count_++] = i;
        ++touches;
      }
      slot.valid = false;
      const uint32_t offset = start - slot.key.base;
      const uint32_t count = stop - start;
      std::memcpy(slot.pending.data() + offset, staged + (start - destination), count);
      for (uint32_t j = offset; j < offset + count; ++j)
        slot.coverage[j] = true;
    }
    CountIndexed(indexed_census_.copy_calls, 1);
    CountIndexed(indexed_census_.lookup_comparisons, comparisons);
    CountIndexed(indexed_census_.candidate_visits, candidates);
    CountIndexed(indexed_census_.first_touches, touches);
    if (!valid) {
      IndexedInvariantFailure();
      return false;
    }
    return true;
  }
  // Two batched additions per operation, never a global update per slot.
  // Visits include empty slots but exclude validation failures before a scan.
  // These are loop visits, not bytes, timings, unique windows or total CP cost.
  void CountCapacity(uint64_t& value, uint64_t count) noexcept {
    if (census_.enabled)
      SaturatingAdd(value, count, capacity_census_.saturated);
  }
  void CountCapacityScan(uint64_t& calls, uint64_t& slots, uint32_t visited) noexcept {
    CountCapacity(calls, 1);
    CountCapacity(slots, visited);
  }
  void RetireHistory(bool force_unknown = false) noexcept {
    CountHistory(history_census_.retirements);
    // Empty startup retirement loses no registration history. Absence is still
    // unknown, not cold; later reset/toggle uncertainty is separately labelled.
    history_retired_ |= force_unknown || last_registration_ != 0 || history_census_.entries != 0;
    for (uint32_t i = 0; i < history_census_.entries; ++i)
      CountHistory(history_census_.records_retired);
    history_census_.entries = 0;
    next_history_eviction_ = 0;
    history_overflowed_ = false;
    for (uint32_t i = 0; i < active_capacity_; ++i)
      slots_[i].history = {HistoryOrigin::kRetiredUnknown, 0, false};
  }
  void RecordEviction(const Slot& slot) noexcept {
    uint32_t index = 0;
    for (; index < history_census_.entries; ++index) {
      if (history_[index].key == slot.key) {
        CountHistory(history_census_.records_updated);
        break;
      }
    }
    if (index == history_census_.entries) {
      CountHistory(history_census_.records_inserted);
      if (index == kHistoryCapacity) {
        index = next_history_eviction_;
        next_history_eviction_ = (next_history_eviction_ + 1) % kHistoryCapacity;
        history_overflowed_ = true;
        CountHistory(history_census_.records_overwritten);
      } else
        ++history_census_.entries;
    }
    history_[index] = {slot.key, slot.page_sequence, slot.valid};
  }
  void CountHistoryMissing(const Slot& slot, uint64_t page_sequence) noexcept {
    if (!history_census_.enabled)
      return;
    const uint32_t origin = uint32_t(slot.history.origin);
    CountHistory(history_census_.no_publication);
    CountHistory(history_census_.missing[origin]);
    if (slot.missing == MissingPublication::kNeverObservedCopy) {
      CountHistory(history_census_.never_copy);
      CountHistory(history_census_.never[origin]);
    }
    if (slot.history.origin != HistoryOrigin::kEvictedRevisit)
      return;
    if (!slot.history.valid)
      CountHistory(history_census_.revisit_former_invalid);
    else {
      CountHistory(history_census_.revisit_former_valid);
      // Comparison is at THIS miss, not at eviction. It cannot grant admission
      // and is not a completion fence, byte comparison or recoverable-hit count.
      if (!page_sequence || !slot.history.page_sequence)
        CountHistory(history_census_.former_page_unknown);
      else if (page_sequence == slot.history.page_sequence)
        CountHistory(history_census_.former_page_equal);
      else
        CountHistory(history_census_.former_page_different);
    }
  }
  static bool RangeValid(uint32_t base, uint32_t length) noexcept {
    return base <= kBufferBytes && length <= kBufferBytes - base;
  }
  void InvalidatePublications() noexcept {
    CountIndexed(indexed_census_.global_invalidations, 1);
    touched_count_ = 0;
    Count(census_.protocol_invalidations);
    for (uint32_t i = 0; i < active_capacity_; ++i) {
      auto& slot = slots_[i];
      slot.valid = false;
      if (census_.enabled)
        slot.missing = MissingPublication::kProtocolInvalidation;
    }
  }
  void Count(uint64_t& value) noexcept {
    if (census_.enabled)
      SaturatingIncrement(value, census_.saturated);
  }
  void CountMissing(const Slot& slot) noexcept {
    if (!census_.enabled)
      return;
    Count(census_.no_publication);
    const auto reason = uint32_t(slot.missing) < uint32_t(MissingPublication::kCount)
                            ? slot.missing
                            : MissingPublication::kUnknown;
    Count(census_.missing[uint32_t(reason)]);
    if (reason == MissingPublication::kPartialBeforePublication ||
        reason == MissingPublication::kPartialAfterPublication) {
      if (slot.partial_coverage > 0 && slot.partial_coverage < 64)
        Count(census_.miss_partial_1_63);
      else if (slot.partial_coverage == 64)
        Count(census_.miss_partial_64);
      else if (slot.partial_coverage > 64 && slot.partial_coverage < kPayloadBytes)
        Count(census_.miss_partial_65_83);
    }
  }

  std::array<Slot, kMaximumCapacity> slots_{};
  uint32_t active_capacity_ = kCapacity;
  uint64_t generation_ = 0, last_registration_ = 0, last_upload_ = 0, last_draw_ = 0;
  uint64_t upload_draw_serial_ = 0;
  uint32_t next_eviction_ = 0;
  bool bound_ = false, upload_active_ = false;
  DrawToken active_draw_{};
  Census census_{};
  CapacityCensus capacity_census_{};
  IndexedCensus indexed_census_{};
  bool indexed_uploads_ = false;
  // Two slot-ID lists plus one upload token per slot: <=4KiB payload-free
  // indexing metadata. No allocations, backend pointers, or history bytes.
  static_assert(kMaximumCapacity * (2 * sizeof(uint32_t) + sizeof(uint64_t)) <= 4096);
  std::array<uint32_t, kMaximumCapacity> sorted_slots_{}, touched_slots_{};
  uint32_t sorted_count_ = 0, touched_count_ = 0;
  std::array<HistoryRecord, kHistoryCapacity> history_{};
  HistoryCensus history_census_{};
  uint32_t next_history_eviction_ = 0;
  bool history_overflowed_ = false, history_retired_ = false;
  bool history_ever_enabled_ = false;
};

}  // namespace rex::gpu
