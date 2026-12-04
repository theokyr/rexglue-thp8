/**
 * @file        tests/unit/gpu/retained_clear_payload_witness_test.cpp
 * @brief       Retained clear payload witness (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "rex_test.h"

#include <array>
#include <rex/gpu/native_guest_output.h>
#include <rex/gpu/retained_clear_payload_witness.h>

using rex::gpu::NativeGuestClearPayloadSource;
using rex::gpu::NativeGuestRetainedClearPayload;
using rex::gpu::NativeGuestRetainedClearPayloadMatches;
using rex::gpu::RetainedClearPayloadWitness;

namespace {
struct Fixture {
  using Cache = RetainedClearPayloadWitness;
  Cache cache;
  Cache::Key key{7, 4096, 4099, 0x00150002};
  Cache::Handle handle;
  Cache::DrawToken draw;
  std::array<uint8_t, 4096> staging{};
  std::array<uint64_t, Cache::kMaximumCapacity> sequences{};
  explicit Fixture(bool census = false, bool history = false, bool capacity256 = false) {
    cache.SetCensusEnabled(census);
    cache.SetHistoryEnabled(history);
    cache.SetCapacity256(capacity256);
    REQUIRE(cache.BindBuffer(7));
    handle = cache.Register(key);
    REQUIRE(handle.registration != 0);
    draw = cache.BeginDraw(100);
    for (uint32_t i = 0; i < staging.size(); ++i)
      staging[i] = uint8_t(i * 13 + 9);
    sequences[handle.slot] = 71;
  }
  void Publish() {
    REQUIRE(cache.BeginUpload(900));
    REQUIRE(cache.ObserveCopiedBytes(key.base, staging.data(), staging.size()));
    REQUIRE(cache.FinishUpload(true, sequences));
  }
  bool Read(Cache::Snapshot* out, uint64_t sequence = 71) {
    return cache.ReadCurrent(draw, handle, key, sequence, out);
  }
};

void CheckCensusAccounting(const Fixture::Cache::Census& census) {
  REQUIRE_FALSE(census.saturated);
  uint64_t missing = 0, clears = 0;
  for (auto value : census.missing)
    missing += value;
  for (auto value : census.clear_reasons)
    clears += value;
  CHECK(census.no_publication == missing);
  CHECK(census.clears == clears);
  using Missing = Fixture::Cache::MissingPublication;
  CHECK(census.missing[uint32_t(Missing::kPartialBeforePublication)] +
            census.missing[uint32_t(Missing::kPartialAfterPublication)] ==
        census.miss_partial_1_63 + census.miss_partial_64 + census.miss_partial_65_83);
  CHECK(census.eviction_published <= census.eviction_occupied);
  CHECK(census.eviction_occupied <= census.registration_new);
}
}  // namespace

REX_TEST_CASE("Retained clear keeps actual staging bytes and original upload across draws",
              "[gpu]") {
  Fixture f;
  Fixture::Cache::Snapshot first{}, retained{};
  CHECK_FALSE(f.Read(&first));
  f.Publish();
  REQUIRE(f.Read(&first));
  CHECK(first.upload_serial == 900);
  CHECK(first.upload_draw_serial == 100);
  CHECK(first.current_draw.serial == 100);
  // Upload and draw namespaces intentionally have unrelated numeric values.
  REQUIRE(f.cache.EndDraw(f.draw));
  f.draw = f.cache.BeginDraw(101);
  f.staging.fill(0);  // Staging pool reuse cannot alter the owned publication.
  REQUIRE(f.Read(&retained));
  CHECK(retained.upload_serial == first.upload_serial);
  CHECK(retained.upload_draw_serial == first.upload_draw_serial);
  CHECK(retained.current_draw.serial == 101);
  CHECK(retained.bytes == first.bytes);
  CHECK(retained.bytes[0] == 9);
  CHECK_FALSE(f.cache.ReadCurrent(first.current_draw, f.handle, f.key, 71, &retained));
}

REX_TEST_CASE("Retained clear page mismatch cannot be repaired by a later adopted identity",
              "[gpu]") {
  Fixture f;
  f.Publish();
  Fixture::Cache::Snapshot out{};
  REQUIRE(f.Read(&out));
  CHECK_FALSE(f.Read(&out, 72));
  CHECK(out.upload_serial == 0);
  CHECK_FALSE(f.Read(&out, 71));
  // Only another actual complete staging transaction restores publication.
  REQUIRE(f.cache.BeginUpload(901));
  REQUIRE(f.cache.ObserveCopiedBytes(f.key.base, f.staging.data(), 84));
  f.sequences[f.handle.slot] = 73;
  REQUIRE(f.cache.FinishUpload(true, f.sequences));
  REQUIRE(f.Read(&out, 73));
  CHECK(out.upload_serial == 901);
}

REX_TEST_CASE("Retained upload draw association is fixed when its real transaction begins",
              "[gpu]") {
  Fixture f;
  REQUIRE(f.cache.BeginUpload(900));
  REQUIRE(f.cache.ObserveCopiedBytes(f.key.base, f.staging.data(), 84));
  REQUIRE(f.cache.EndDraw(f.draw));
  f.draw = f.cache.BeginDraw(101);
  REQUIRE(f.cache.FinishUpload(true, f.sequences));
  Fixture::Cache::Snapshot out{};
  REQUIRE(f.Read(&out));
  CHECK(out.upload_serial == 900);
  CHECK(out.upload_draw_serial == 100);
  CHECK(out.current_draw.serial == 101);
}

REX_TEST_CASE("Retained clear upload partial failure and unknown input fail closed", "[gpu]") {
  Fixture f;
  f.Publish();
  Fixture::Cache::Snapshot out{};
  REQUIRE(f.cache.BeginUpload(901));
  SECTION("partial overlap") {
    REQUIRE(f.cache.ObserveCopiedBytes(f.key.base + 1, f.staging.data(), 83));
    REQUIRE(f.cache.FinishUpload(true, f.sequences));
  }
  SECTION("failed transaction") {
    REQUIRE(f.cache.ObserveCopiedBytes(f.key.base, f.staging.data(), 84));
    CHECK_FALSE(f.cache.FinishUpload(false, f.sequences));
  }
  SECTION("unknown mapping") {
    CHECK_FALSE(f.cache.ObserveCopiedBytes(f.key.base, nullptr, 84));
  }
  SECTION("zero page sequence") {
    REQUIRE(f.cache.ObserveCopiedBytes(f.key.base, f.staging.data(), 84));
    f.sequences.fill(0);
    REQUIRE(f.cache.FinishUpload(true, f.sequences));
  }
  CHECK_FALSE(f.Read(&out));
}

REX_TEST_CASE("Retained clear requires complete interior and cross-page copy coverage", "[gpu]") {
  Fixture f;
  f.key.base = 8192 - 40;
  f.handle = f.cache.Register(f.key);
  f.sequences[f.handle.slot] = 72;
  REQUIRE(f.cache.BeginUpload(900));
  REQUIRE(f.cache.ObserveCopiedBytes(4096, f.staging.data(), 4096));
  REQUIRE(f.cache.ObserveCopiedBytes(8192, f.staging.data(), 4096));
  REQUIRE(f.cache.FinishUpload(true, f.sequences));
  Fixture::Cache::Snapshot out{};
  REQUIRE(f.Read(&out, 72));
  CHECK(out.bytes[0] == f.staging[4056]);
  CHECK(out.bytes[40] == f.staging[0]);
  CHECK_FALSE(f.Read(&out, 73));
}

REX_TEST_CASE("Retained clear eviction reset buffer generation and descriptor changes retire proof",
              "[gpu]") {
  Fixture f;
  f.Publish();
  Fixture::Cache::Snapshot out{};
  SECTION("eviction") {
    for (uint32_t i = 0; i < Fixture::Cache::kCapacity; ++i) {
      auto key = f.key;
      key.base += (i + 1) * 128;
      REQUIRE(f.cache.Register(key).registration != 0);
    }
  }
  SECTION("cache reset") {
    f.cache.Clear();
  }
  SECTION("buffer destruction") {
    f.cache.InvalidateBuffer();
  }
  SECTION("new lifetime") {
    REQUIRE(f.cache.BindBuffer(8));
  }
  SECTION("reused lifetime") {
    CHECK_FALSE(f.cache.BindBuffer(7));
  }
  SECTION("changed descriptor") {
    f.key.descriptor_1 ^= 4;
  }
  CHECK_FALSE(f.Read(&out));
  CHECK(out.upload_serial == 0);
}

REX_TEST_CASE("Retained clear begin upload and current draw reject recycled transaction tokens",
              "[gpu]") {
  Fixture f;
  f.Publish();
  Fixture::Cache::Snapshot out{};
  SECTION("duplicate upload") {
    CHECK_FALSE(f.cache.BeginUpload(900));
  }
  SECTION("upload in progress") {
    REQUIRE(f.cache.BeginUpload(901));
  }
  SECTION("draw ended") {
    REQUIRE(f.cache.EndDraw(f.draw));
  }
  SECTION("duplicate draw") {
    REQUIRE(f.cache.EndDraw(f.draw));
    CHECK(f.cache.BeginDraw(100).serial == 0);
  }
  CHECK_FALSE(f.Read(&out));
}

REX_TEST_CASE("Clear issue requires exact echoed draw upload descriptor page and owned bytes",
              "[gpu]") {
  NativeGuestRetainedClearPayload proof{};
  proof.source = NativeGuestClearPayloadSource::kRetainedStaging;
  proof.current_draw_serial = 101;
  proof.original_upload_serial = 900;
  proof.original_upload_draw_serial = 100;
  proof.buffer_generation = 7;
  proof.registration_serial = 8;
  proof.page_write_sequence = 71;
  proof.guest_base = 4096;
  proof.descriptor_0 = 4099;
  proof.descriptor_1 = 0x00150002;
  REQUIRE(NativeGuestRetainedClearPayloadMatches(proof, proof));
  auto requested = proof;
  SECTION("source") {
    requested.source = NativeGuestClearPayloadSource::kFreshStaging;
  }
  SECTION("current draw") {
    ++requested.current_draw_serial;
  }
  SECTION("original upload") {
    ++requested.original_upload_serial;
  }
  SECTION("original upload draw") {
    ++requested.original_upload_draw_serial;
  }
  SECTION("buffer generation") {
    ++requested.buffer_generation;
  }
  SECTION("registration") {
    ++requested.registration_serial;
  }
  SECTION("page sequence") {
    ++requested.page_write_sequence;
  }
  SECTION("base") {
    ++requested.guest_base;
  }
  SECTION("descriptor 0") {
    ++requested.descriptor_0;
  }
  SECTION("descriptor 1") {
    ++requested.descriptor_1;
  }
  SECTION("last payload byte") {
    ++requested.bytes[83];
  }
  CHECK_FALSE(NativeGuestRetainedClearPayloadMatches(proof, requested));
  CHECK_FALSE(NativeGuestRetainedClearPayloadMatches({}, {}));
}

REX_TEST_CASE(
    "Retained clear census counts current-registration never-copy misses and aggregate eviction",
    "[gpu]") {
  Fixture f(true);
  Fixture::Cache::Snapshot out{};
  using Missing = Fixture::Cache::MissingPublication;
  CHECK_FALSE(f.Read(&out));
  f.Publish();
  REQUIRE(f.Read(&out));
  CHECK(f.cache.Register(f.key) == f.handle);
  for (uint32_t i = 0; i < Fixture::Cache::kCapacity; ++i) {
    auto key = f.key;
    key.base += (i + 1) * 128;
    REQUIRE(f.cache.Register(key).registration != 0);
  }
  const auto evicted = f.cache.census();
  CHECK(evicted.eviction_occupied == 1);
  CHECK(evicted.eviction_published == 1);
  CHECK(evicted.registration_new == 65);
  CHECK(evicted.registration_reused == 1);
  // No tombstone is retained: the new registration truthfully has no copy,
  // and the census must not invent an individual eviction-miss attribution.
  f.handle = f.cache.Register(f.key);
  CHECK_FALSE(f.Read(&out));
  const auto census = f.cache.census();
  CHECK(census.missing[uint32_t(Missing::kNeverObservedCopy)] == 2);
  CHECK(census.eviction_occupied == 2);
  CHECK(census.eviction_published == 1);
  CheckCensusAccounting(census);
  CHECK(f.cache.census() == census);  // Snapshot reads have no side effect.
}

REX_TEST_CASE(
    "Retained clear census separates partial before and after publication with persistent coverage",
    "[gpu]") {
  Fixture f(true);
  Fixture::Cache::Snapshot out{};
  using Missing = Fixture::Cache::MissingPublication;
  uint64_t serial = 900;
  for (const uint32_t coverage : {1u, 63u, 64u, 65u, 83u}) {
    REQUIRE(f.cache.BeginUpload(serial++));
    REQUIRE(f.cache.ObserveCopiedBytes(f.key.base, f.staging.data(), coverage));
    REQUIRE(f.cache.FinishUpload(true, f.sequences));
    CHECK_FALSE(f.Read(&out));
  }
  REQUIRE(f.cache.BeginUpload(serial++));
  REQUIRE(f.cache.ObserveCopiedBytes(f.key.base, f.staging.data(), 84));
  REQUIRE(f.cache.FinishUpload(true, f.sequences));
  REQUIRE(f.Read(&out));
  REQUIRE(f.cache.BeginUpload(serial++));
  REQUIRE(f.cache.ObserveCopiedBytes(f.key.base, f.staging.data(), 64));
  REQUIRE(f.cache.FinishUpload(true, f.sequences));
  CHECK_FALSE(f.Read(&out));
  // An unrelated transaction resets pending copy coverage, but must not
  // erase the recorded reason/coverage of the invalid publication.
  REQUIRE(f.cache.BeginUpload(serial++));
  REQUIRE(f.cache.ObserveCopiedBytes(f.key.base + 1000, f.staging.data(), 84));
  REQUIRE(f.cache.FinishUpload(true, f.sequences));
  CHECK_FALSE(f.Read(&out));
  const auto census = f.cache.census();
  CHECK(census.missing[uint32_t(Missing::kPartialBeforePublication)] == 5);
  CHECK(census.missing[uint32_t(Missing::kPartialAfterPublication)] == 2);
  CHECK(census.miss_partial_1_63 == 2);
  CHECK(census.miss_partial_64 == 3);
  CHECK(census.miss_partial_65_83 == 2);
  CHECK(census.publications_partial == 6);  // Window events, not read count.
  CHECK(census.publications_complete == 1);
  CHECK(census.uploads_started == 8);  // Includes the unrelated transaction.
  CheckCensusAccounting(census);
}

REX_TEST_CASE("Retained clear census separates prior page failure protocol and late-enable unknown",
              "[gpu]") {
  Fixture f(true);
  f.Publish();
  Fixture::Cache::Snapshot out{};
  Fixture::Cache::ReadResult read_result{};
  using Missing = Fixture::Cache::MissingPublication;
  auto expected = Missing::kUnknown;
  SECTION("page invalidation is counted once before repeated NoPublication reads") {
    CHECK_FALSE(f.cache.ReadCurrent(f.draw, f.handle, f.key, 72, &out, &read_result));
    CHECK(read_result == Fixture::Cache::ReadResult::kPageSequenceChanged);
    CHECK(f.cache.census().no_publication == 0);
    CHECK(f.cache.census().page_invalidations == 1);
    expected = Missing::kPriorPageInvalidation;
  }
  SECTION("failed transaction without adapter-wide reset") {
    REQUIRE(f.cache.BeginUpload(901));
    REQUIRE(f.cache.ObserveCopiedBytes(f.key.base, f.staging.data(), 84));
    CHECK_FALSE(f.cache.FinishUpload(false, f.sequences));
    expected = Missing::kFailedUpload;
  }
  SECTION("invalid copy protocol") {
    REQUIRE(f.cache.BeginUpload(901));
    CHECK_FALSE(f.cache.ObserveCopiedBytes(f.key.base, nullptr, 84));
    expected = Missing::kProtocolInvalidation;
  }
  SECTION("zero page sequence") {
    REQUIRE(f.cache.BeginUpload(901));
    REQUIRE(f.cache.ObserveCopiedBytes(f.key.base, f.staging.data(), 84));
    f.sequences.fill(0);
    REQUIRE(f.cache.FinishUpload(true, f.sequences));
    expected = Missing::kProtocolInvalidation;
  }
  SECTION("late enabling cannot reconstruct discarded diagnostic history") {
    f.cache.SetCensusEnabled(false);
    REQUIRE(f.cache.BeginUpload(901));
    REQUIRE(f.cache.ObserveCopiedBytes(f.key.base, f.staging.data(), 64));
    REQUIRE(f.cache.FinishUpload(true, f.sequences));
    f.cache.SetCensusEnabled(true);
  }
  CHECK_FALSE(f.Read(&out));
  CHECK_FALSE(f.Read(&out));
  const auto census = f.cache.census();
  CHECK(census.no_publication == 2);
  CHECK(census.missing[uint32_t(expected)] == 2);
  CheckCensusAccounting(census);
}

REX_TEST_CASE("Retained clear census is admission-neutral and disabled counters stay empty",
              "[gpu]") {
  Fixture on(true), off;
  Fixture::Cache::Snapshot observed{}, control{};
  for (uint32_t step = 0; step < 7; ++step) {
    if (step != 2 && step != 5) {
      for (auto* f : {&on, &off}) {
        REQUIRE(f->cache.BeginUpload(900 + step));
        const uint32_t bytes = step == 1 || step == 6 ? 64 : 84;
        REQUIRE(f->cache.ObserveCopiedBytes(f->key.base, f->staging.data(), bytes));
        REQUIRE(f->cache.FinishUpload(true, f->sequences));
      }
    }
    Fixture::Cache::ReadResult a{}, b{};
    const uint64_t sequence = step == 5 ? 72 : 71;
    CHECK(on.cache.ReadCurrent(on.draw, on.handle, on.key, sequence, &observed, &a) ==
          off.cache.ReadCurrent(off.draw, off.handle, off.key, sequence, &control, &b));
    CHECK(a == b);
    CHECK(observed.key == control.key);
    CHECK(observed.registration == control.registration);
    CHECK(observed.current_draw == control.current_draw);
    CHECK(observed.upload_serial == control.upload_serial);
    CHECK(observed.upload_draw_serial == control.upload_draw_serial);
    CHECK(observed.page_write_sequence == control.page_write_sequence);
    CHECK(observed.bytes == control.bytes);
  }
  CHECK(off.cache.census() == Fixture::Cache::Census{});
  CheckCensusAccounting(on.cache.census());
}

REX_TEST_CASE("Retained clear census resets are explicit events without invented per-key history",
              "[gpu]") {
  Fixture f(true);
  f.Publish();
  using Clear = Fixture::Cache::ClearReason;
  f.cache.Clear(Clear::kCacheReset);
  f.handle = f.cache.Register(f.key);
  f.draw = f.cache.BeginDraw(101);
  Fixture::Cache::Snapshot out{};
  CHECK_FALSE(f.Read(&out));
  const auto census = f.cache.census();
  CHECK(census.clear_reasons[uint32_t(Clear::kBufferBind)] == 1);
  CHECK(census.clear_reasons[uint32_t(Clear::kCacheReset)] == 1);
  CHECK(census.missing[uint32_t(Fixture::Cache::MissingPublication::kNeverObservedCopy)] == 1);
  CheckCensusAccounting(census);
}

REX_TEST_CASE("Retained clear census saturation never wraps and marks lost increments", "[gpu]") {
  uint64_t count = UINT64_MAX - 1;
  bool saturated = false;
  Fixture::Cache::SaturatingIncrement(count, saturated);
  CHECK(count == UINT64_MAX);
  CHECK_FALSE(saturated);
  Fixture::Cache::SaturatingIncrement(count, saturated);
  CHECK(count == UINT64_MAX);
  CHECK(saturated);
  Fixture::Cache::SaturatingIncrement(count, saturated);
  CHECK(count == UINT64_MAX);
}

namespace {
using History = Fixture::Cache::HistoryOrigin;
Fixture::Cache::Key HistoryKey(uint32_t index) {
  return {7, 0x10000 + index * 128, 3 + index * 128, 0x00150002};
}
void EvictOriginal(Fixture& f) {
  for (uint32_t i = 0; i < Fixture::Cache::kCapacity; ++i)
    REQUIRE(f.cache.Register(HistoryKey(i)).registration != 0);
}
void CheckHistoryAccounting(const Fixture::Cache::HistoryCensus& h) {
  REQUIRE_FALSE(h.saturated);
  uint64_t missing = 0, never = 0;
  for (uint32_t i = 0; i < uint32_t(History::kCount); ++i) {
    missing += h.missing[i];
    never += h.never[i];
    CHECK(h.never[i] <= h.missing[i]);
  }
  CHECK(missing == h.no_publication);
  CHECK(never == h.never_copy);
  CHECK(h.missing[uint32_t(History::kEvictedRevisit)] ==
        h.revisit_former_valid + h.revisit_former_invalid);
  CHECK(h.revisit_former_valid ==
        h.former_page_equal + h.former_page_different + h.former_page_unknown);
  CHECK(h.entries <= Fixture::Cache::kHistoryCapacity);
  CHECK(h.records_inserted == h.entries + h.records_overwritten + h.records_retired);
}
}  // namespace

REX_TEST_CASE("Retained clear history exact revisits preserve metadata but never payload admission",
              "[gpu]") {
  Fixture f(true, true);
  bool published = true;
  uint64_t page = 71;
  SECTION("equal buffer write identity is still not an admitted payload") {}
  SECTION("different buffer write identity") {
    page = 72;
  }
  SECTION("unknown current page identity") {
    page = 0;
  }
  SECTION("unpublished evicted slot") {
    published = false;
  }
  if (published)
    f.Publish();
  EvictOriginal(f);
  f.handle = f.cache.Register(f.key);
  Fixture::Cache::Snapshot out{};
  CHECK_FALSE(f.Read(&out, page));
  CHECK(out.upload_serial == 0);
  const auto h = f.cache.history_census();
  CHECK(h.missing[uint32_t(History::kEvictedRevisit)] == 1);
  CHECK(h.never[uint32_t(History::kEvictedRevisit)] == 1);
  CHECK(h.revisit_former_valid == uint64_t(published));
  CHECK(h.revisit_former_invalid == uint64_t(!published));
  CHECK(h.former_page_equal == uint64_t(published && page == 71));
  CHECK(h.former_page_different == uint64_t(published && page == 72));
  CHECK(h.former_page_unknown == uint64_t(published && page == 0));
  CHECK(f.cache.history_census() == h);
  CheckHistoryAccounting(h);
}

REX_TEST_CASE("Retained clear history uses exact descriptors and latest eviction metadata",
              "[gpu]") {
  Fixture f(true, true);
  f.Publish();
  EvictOriginal(f);
  f.handle = f.cache.Register(f.key);
  // Revisit has no publication. Replace the older valid-bit tombstone on
  // eviction, rather than letting duplicate stale metadata win the next lookup.
  for (uint32_t i = 64; i < 128; ++i)
    f.cache.Register(HistoryKey(i));
  f.handle = f.cache.Register(f.key);
  Fixture::Cache::Snapshot out{};
  CHECK_FALSE(f.Read(&out));
  auto h = f.cache.history_census();
  CHECK(h.revisit_former_valid == 0);
  CHECK(h.revisit_former_invalid == 1);
  CHECK(h.records_updated >= 1);
  ++f.key.descriptor_1;
  f.handle = f.cache.Register(f.key);
  CHECK_FALSE(f.Read(&out));
  ++f.key.descriptor_0;
  f.handle = f.cache.Register(f.key);
  CHECK_FALSE(f.Read(&out));
  ++f.key.base;
  f.handle = f.cache.Register(f.key);
  CHECK_FALSE(f.Read(&out));
  h = f.cache.history_census();
  CHECK(h.missing[uint32_t(History::kNoHistoryUnknown)] == 3);
  CheckHistoryAccounting(h);
}

REX_TEST_CASE(
    "Retained clear history overflow is bounded and exact positives survive unknown absence",
    "[gpu]") {
  Fixture f(true, true);
  for (uint32_t i = 0; i < Fixture::Cache::kHistoryCapacity + 65; ++i)
    REQUIRE(f.cache.Register(HistoryKey(i)).registration != 0);
  CHECK(f.cache.history_census().entries == Fixture::Cache::kHistoryCapacity);
  CHECK(f.cache.history_census().records_overwritten > 0);
  f.handle = f.cache.Register(f.key);
  Fixture::Cache::Snapshot out{};
  CHECK_FALSE(f.Read(&out));
  f.key = HistoryKey(100);
  f.handle = f.cache.Register(f.key);
  CHECK_FALSE(f.Read(&out));
  const auto h = f.cache.history_census();
  CHECK(h.missing[uint32_t(History::kOverflowUnknown)] == 1);
  CHECK(h.missing[uint32_t(History::kEvictedRevisit)] == 1);
  CheckHistoryAccounting(h);
}

REX_TEST_CASE("Retained clear history resets toggles and lifetimes retire uncertain lineage",
              "[gpu]") {
  Fixture f(true, true);
  f.Publish();
  EvictOriginal(f);
  SECTION("cache reset") {
    f.cache.Clear(Fixture::Cache::ClearReason::kCacheReset);
  }
  SECTION("history toggle") {
    f.cache.SetHistoryEnabled(false);
    f.cache.SetHistoryEnabled(true);
  }
  SECTION("census toggle disables history until explicitly enabled again") {
    f.cache.SetCensusEnabled(false);
    CHECK_FALSE(f.cache.history_census().enabled);
    f.cache.SetHistoryEnabled(true);
    CHECK_FALSE(f.cache.history_census().enabled);
    f.cache.SetCensusEnabled(true);
    f.cache.SetHistoryEnabled(true);
  }
  SECTION("new buffer generation") {
    REQUIRE(f.cache.BindBuffer(8));
    f.key.buffer_generation = 8;
  }
  f.cache.EndDraw(f.draw);
  f.draw = f.cache.BeginDraw(101);
  f.handle = f.cache.Register(f.key);
  Fixture::Cache::Snapshot out{};
  CHECK_FALSE(f.Read(&out));
  const auto h = f.cache.history_census();
  CHECK(h.missing[uint32_t(History::kRetiredUnknown)] == 1);
  CHECK(h.records_retired > 0);
  CheckHistoryAccounting(h);
}

REX_TEST_CASE("Retained clear history copies incoming lineage before its record is overwritten",
              "[gpu]") {
  Fixture f(true, true);
  f.Publish();
  for (uint32_t i = 0; i < Fixture::Cache::kHistoryCapacity + Fixture::Cache::kCapacity - 1; ++i)
    REQUIRE(f.cache.Register(HistoryKey(i)).registration != 0);
  CHECK(f.cache.history_census().entries == Fixture::Cache::kHistoryCapacity);
  CHECK(f.cache.history_census().records_overwritten == 0);
  f.handle = f.cache.Register(f.key);  // Victim insertion overwrites original's tombstone.
  Fixture::Cache::Snapshot out{};
  CHECK_FALSE(f.Read(&out));
  const auto h = f.cache.history_census();
  CHECK(h.records_overwritten == 1);
  CHECK(h.missing[uint32_t(History::kEvictedRevisit)] == 1);
  CHECK(h.former_page_equal == 1);
  CheckHistoryAccounting(h);
}

REX_TEST_CASE("Retained clear history reuses immutable registration lineage", "[gpu]") {
  Fixture f(true, true);
  Fixture::Cache::Snapshot out{};
  CHECK_FALSE(f.Read(&out));
  REQUIRE(f.cache.Register(f.key) == f.handle);
  CHECK_FALSE(f.Read(&out));
  CHECK(f.cache.history_census().missing[uint32_t(History::kNoHistoryUnknown)] == 2);
  CheckHistoryAccounting(f.cache.history_census());
}

REX_TEST_CASE("Retained clear history leaves base census payloads and reasons unchanged", "[gpu]") {
  Fixture on(true, true), off(true);
  Fixture::Cache::Snapshot observed{}, control{};
  for (auto* f : {&on, &off}) {
    f->Publish();
    EvictOriginal(*f);
    f->handle = f->cache.Register(f->key);
  }
  for (uint32_t step = 0; step < 5; ++step) {
    if (step == 1 || step == 2) {
      for (auto* f : {&on, &off}) {
        REQUIRE(f->cache.BeginUpload(901 + step));
        REQUIRE(f->cache.ObserveCopiedBytes(f->key.base, f->staging.data(), step == 1 ? 84 : 64));
        f->sequences[f->handle.slot] = 71;
        REQUIRE(f->cache.FinishUpload(true, f->sequences));
      }
    }
    Fixture::Cache::ReadResult a{}, b{};
    CHECK(on.cache.ReadCurrent(on.draw, on.handle, on.key, 71, &observed, &a) ==
          off.cache.ReadCurrent(off.draw, off.handle, off.key, 71, &control, &b));
    CHECK(a == b);
    CHECK(observed.key == control.key);
    CHECK(observed.registration == control.registration);
    CHECK(observed.current_draw == control.current_draw);
    CHECK(observed.upload_serial == control.upload_serial);
    CHECK(observed.upload_draw_serial == control.upload_draw_serial);
    CHECK(observed.page_write_sequence == control.page_write_sequence);
    CHECK(observed.bytes == control.bytes);
    CHECK(on.cache.census() == off.cache.census());
  }
  CHECK(off.cache.history_census() == Fixture::Cache::HistoryCensus{});
  CheckHistoryAccounting(on.cache.history_census());
}

REX_TEST_CASE("Retained clear capacity preserves registration to observe intervening real uploads",
              "[gpu]") {
  Fixture standard(true), expanded(true, false, true);
  Fixture::Cache::Snapshot a{}, b{};
  for (auto* f : {&standard, &expanded}) {
    f->Publish();
    EvictOriginal(*f);  // 64 other keys retire only the default64 registration.
    f->staging.fill(0xc7);
    REQUIRE(f->cache.BeginUpload(901));
    REQUIRE(f->cache.ObserveCopiedBytes(f->key.base, f->staging.data(), 84));
    f->sequences[f->handle.slot] = 72;
    REQUIRE(f->cache.FinishUpload(true, f->sequences));
    f->handle = f->cache.Register(f->key);
  }
  CHECK_FALSE(standard.Read(&a, 72));
  REQUIRE(expanded.Read(&b, 72));
  CHECK(b.upload_serial == 901);
  CHECK(b.bytes[83] == 0xc7);
  CHECK(standard.cache.census().eviction_occupied > 0);
  CHECK(expanded.cache.census().eviction_occupied == 0);
  CHECK(standard.cache.active_capacity() == 64);
  CHECK(expanded.cache.active_capacity() == 256);
}

REX_TEST_CASE("Retained clear capacity256 keeps exact FIFO and admits the highest active slot",
              "[gpu]") {
  Fixture f(true, true, true);
  const auto original = f.handle;
  for (uint32_t i = 0; i < 255; ++i)
    f.cache.Register(HistoryKey(i));
  f.key = HistoryKey(254);
  f.handle = f.cache.Register(f.key);
  REQUIRE(f.handle.slot == 255);
  f.sequences[f.handle.slot] = 71;
  f.Publish();
  Fixture::Cache::Snapshot out{};
  REQUIRE(f.Read(&out));
  CHECK(out.bytes[83] == f.staging[83]);
  const auto wrapped = f.cache.Register(HistoryKey(255));
  CHECK(wrapped.slot == original.slot);
  CHECK(wrapped.registration > f.handle.registration);
  CHECK(f.cache.census().eviction_occupied == 1);
  Fixture::Cache::Key key{};
  Fixture::Cache::Handle handle{};
  CHECK_FALSE(f.cache.Window(256, &key, &handle));
}

REX_TEST_CASE(
    "Retained clear capacity toggles retire higher-slot handles and never recycle identities",
    "[gpu]") {
  Fixture f(true, true);
  f.cache.SetCapacity256(true);
  f.draw = f.cache.BeginDraw(101);
  for (uint32_t i = 0; i < 256; ++i)
    f.cache.Register(HistoryKey(i));
  f.key = HistoryKey(255);
  f.handle = f.cache.Register(f.key);
  REQUIRE(f.handle.slot == 255);
  f.sequences[f.handle.slot] = 71;
  f.Publish();
  const auto old_handle = f.handle;
  const auto old_draw = f.draw;
  Fixture::Cache::Snapshot out{};
  REQUIRE(f.Read(&out));
  f.cache.SetCapacity256(false);
  CHECK_FALSE(f.Read(&out));
  Fixture::Cache::Key key{};
  Fixture::Cache::Handle handle{};
  CHECK_FALSE(f.cache.Window(255, &key, &handle));
  f.cache.SetCapacity256(true);
  CHECK_FALSE(f.cache.Window(255, &key, &handle));
  CHECK_FALSE(f.cache.ReadCurrent(old_draw, old_handle, f.key, 71, &out));
  CHECK(f.cache.BeginDraw(101).serial == 0);  // Draw counter was not recycled.
  f.draw = f.cache.BeginDraw(102);
  f.handle = f.cache.Register(f.key);
  CHECK(f.handle.registration > old_handle.registration);
  CHECK_FALSE(f.Read(&out));
  CHECK_FALSE(f.cache.BeginUpload(900));  // Original staging token not recycled.
  REQUIRE(f.cache.BeginUpload(901));
  REQUIRE(f.cache.ObserveCopiedBytes(f.key.base, f.staging.data(), 84));
  f.sequences[f.handle.slot] = 72;
  REQUIRE(f.cache.FinishUpload(true, f.sequences));
  REQUIRE(f.Read(&out, 72));
  CHECK(out.upload_serial == 901);
  CHECK(f.cache.capacity_census().capacity_changes == 3);
}

REX_TEST_CASE("Retained clear capacity census counts exact visited spans with batched additions",
              "[gpu]") {
  bool expanded = false;
  SECTION("default64") {}
  SECTION("explicit256") {
    expanded = true;
  }
  Fixture f(true, false, expanded);
  const uint32_t capacity = expanded ? 256 : 64;
  REQUIRE(f.cache.Register(f.key) == f.handle);  // One visit on the reuse hit.
  auto bad = f.key;
  ++bad.buffer_generation;
  CHECK(f.cache.Register(bad).registration == 0);  // No scan after validation failure.
  f.Publish();
  REQUIRE(f.cache.BeginUpload(901));
  REQUIRE(f.cache.ObserveCopiedBytes(f.key.base, nullptr, 0));
  REQUIRE(f.cache.FinishUpload(true, f.sequences));
  REQUIRE(f.cache.BeginUpload(902));
  CHECK_FALSE(f.cache.ObserveCopiedBytes(f.key.base, nullptr, 84));
  CHECK_FALSE(f.cache.FinishUpload(true, f.sequences));
  const auto c = f.cache.capacity_census();
  CHECK(c.active_capacity == capacity);
  CHECK(c.registration_calls == 2);
  CHECK(c.registration_slots == capacity + 1);
  CHECK(c.upload_prepare_calls == 3);
  CHECK(c.upload_prepare_slots == 3 * capacity);
  CHECK(c.copy_scan_calls == 1);
  CHECK(c.copy_scan_slots == capacity);
  CHECK(c.upload_finish_calls == 2);
  CHECK(c.upload_finish_slots == 2 * capacity);
  CHECK_FALSE(c.saturated);
  CHECK(f.cache.capacity_census() == c);
}

REX_TEST_CASE(
    "Retained clear capacity disabled census stays empty and batched saturation never wraps",
    "[gpu]") {
  Fixture f(false, false, true);
  f.Publish();
  const auto c = f.cache.capacity_census();
  CHECK_FALSE(c.enabled);
  CHECK(c.active_capacity == 256);
  CHECK(c.capacity_changes == 0);
  CHECK(c.registration_calls == 0);
  CHECK(c.upload_prepare_slots == 0);
  CHECK(c.copy_scan_slots == 0);
  CHECK(c.upload_finish_slots == 0);
  uint64_t count = UINT64_MAX - 256;
  bool saturated = false;
  Fixture::Cache::SaturatingAdd(count, 256, saturated);
  CHECK(count == UINT64_MAX);
  CHECK_FALSE(saturated);
  Fixture::Cache::SaturatingAdd(count, 64, saturated);
  CHECK(count == UINT64_MAX);
  CHECK(saturated);
}

REX_TEST_CASE(
    "Retained clear capacity256 preserves partial failure page and pending-upload rejection",
    "[gpu]") {
  Fixture f(true, false, true);
  f.Publish();
  Fixture::Cache::Snapshot out{};
  REQUIRE(f.Read(&out));
  SECTION("partial successful staging transaction") {
    REQUIRE(f.cache.BeginUpload(901));
    REQUIRE(f.cache.ObserveCopiedBytes(f.key.base, f.staging.data(), 83));
    REQUIRE(f.cache.FinishUpload(true, f.sequences));
  }
  SECTION("failed staging transaction") {
    REQUIRE(f.cache.BeginUpload(901));
    REQUIRE(f.cache.ObserveCopiedBytes(f.key.base, f.staging.data(), 84));
    CHECK_FALSE(f.cache.FinishUpload(false, f.sequences));
  }
  SECTION("changed buffer page identity") {
    CHECK_FALSE(f.Read(&out, 72));
  }
  SECTION("capacity change during pending transaction") {
    REQUIRE(f.cache.BeginUpload(901));
    REQUIRE(f.cache.ObserveCopiedBytes(f.key.base, f.staging.data(), 84));
    f.cache.SetCapacity256(false);
    CHECK_FALSE(f.cache.FinishUpload(true, f.sequences));
    f.handle = f.cache.Register(f.key);
    f.draw = f.cache.BeginDraw(101);
  }
  CHECK_FALSE(f.Read(&out));
  CHECK(out.upload_serial == 0);
}

namespace {
struct IndexedPair {
  using Cache = RetainedClearPayloadWitness;
  Cache dense, indexed;
  std::array<uint8_t, 4096> bytes{};
  std::array<uint64_t, Cache::kMaximumCapacity> sequences{};
  Cache::DrawToken draw{};
  IndexedPair() {
    // Select modes before counting, so the two initialization Clear events
    // do not obscure equality of every subsequent admission/census operation.
    dense.SetCapacity256(true);
    indexed.SetCapacity256(true);
    indexed.SetIndexedUploads(true);
    for (auto* c : {&dense, &indexed}) {
      c->SetCensusEnabled(true);
      REQUIRE(c->BindBuffer(7));
    }
    draw = dense.BeginDraw(100);
    REQUIRE(draw == indexed.BeginDraw(100));
    for (uint32_t i = 0; i < bytes.size(); ++i)
      bytes[i] = uint8_t(i * 11 + 3);
    sequences.fill(71);
  }
  Cache::Handle Register(Cache::Key key) {
    const auto a = dense.Register(key), b = indexed.Register(key);
    CHECK(a == b);
    CHECK(dense.census() == indexed.census());
    return a;
  }
  bool Begin(uint64_t serial) {
    const bool a = dense.BeginUpload(serial), b = indexed.BeginUpload(serial);
    CHECK(a == b);
    CHECK(dense.census() == indexed.census());
    return a;
  }
  bool Copy(uint32_t base, const uint8_t* source, uint32_t size) {
    const bool a = dense.ObserveCopiedBytes(base, source, size);
    const bool b = indexed.ObserveCopiedBytes(base, source, size);
    CHECK(a == b);
    CHECK(dense.census() == indexed.census());
    return a;
  }
  bool Finish(bool success = true) {
    const bool a = dense.FinishUpload(success, sequences),
               b = indexed.FinishUpload(success, sequences);
    CHECK(a == b);
    CHECK(dense.census() == indexed.census());
    return a;
  }
  bool Read(Cache::Key key, Cache::Handle handle, uint64_t page = 71) {
    Cache::Snapshot a{}, b{};
    Cache::ReadResult ar{}, br{};
    const bool av = dense.ReadCurrent(draw, handle, key, page, &a, &ar);
    const bool bv = indexed.ReadCurrent(draw, handle, key, page, &b, &br);
    CHECK(av == bv);
    CHECK(ar == br);
    CHECK(a.key == b.key);
    CHECK(a.registration == b.registration);
    CHECK(a.current_draw == b.current_draw);
    CHECK(a.upload_serial == b.upload_serial);
    CHECK(a.upload_draw_serial == b.upload_draw_serial);
    CHECK(a.page_write_sequence == b.page_write_sequence);
    CHECK(a.bytes == b.bytes);
    CHECK(dense.census() == indexed.census());
    return av;
  }
};
}  // namespace

REX_TEST_CASE(
    "Retained clear indexed overlap search matches dense at exact boundaries and duplicate bases",
    "[gpu]") {
  IndexedPair p;
  uint32_t base = 4096;
  SECTION("ordinary page") {}
  SECTION("zero physical base") {
    base = 0;
  }
  SECTION("last physical window") {
    base = IndexedPair::Cache::kBufferBytes - 84;
  }
  SECTION("window crossing a page") {
    base = 4096 - 42;
  }
  const IndexedPair::Cache::Key key{7, base, 3, 84};
  auto alias = key;
  ++alias.descriptor_1;
  const auto h = p.Register(key), ah = p.Register(alias);
  REQUIRE(p.Begin(900));
  REQUIRE(p.Copy(base, p.bytes.data(), 84));
  REQUIRE(p.Finish());
  REQUIRE(p.Read(key, h));
  REQUIRE(p.Read(alias, ah));
  REQUIRE(p.Begin(901));
  if (base >= 1)
    REQUIRE(p.Copy(base - 1, p.bytes.data(), 1));
  if (base + 84 < IndexedPair::Cache::kBufferBytes)
    REQUIRE(p.Copy(base + 84, p.bytes.data(), 1));
  REQUIRE(p.Copy(base, nullptr, 0));
  REQUIRE(p.Finish());
  REQUIRE(p.Read(key, h));  // Merely touching half-open endpoints is no overlap.
  REQUIRE(p.Begin(902));
  REQUIRE(p.Copy(base + 83, p.bytes.data(), 1));
  REQUIRE(p.Finish());
  CHECK_FALSE(p.Read(key, h));
  CHECK_FALSE(p.Read(alias, ah));
}

REX_TEST_CASE(
    "Retained clear indexed interleaved overlapping chunks retain last copy order within one "
    "transaction",
    "[gpu]") {
  IndexedPair p;
  const IndexedPair::Cache::Key a{7, 4096, 3, 84}, b{7, 4300, 7, 84};
  const auto ah = p.Register(a), bh = p.Register(b);
  REQUIRE(p.Begin(900));
  REQUIRE(p.Copy(a.base + 42, p.bytes.data() + 42, 42));
  REQUIRE(p.Copy(b.base, p.bytes.data() + 100, 40));
  REQUIRE(p.Copy(a.base, p.bytes.data(), 60));
  REQUIRE(p.Copy(b.base + 40, p.bytes.data() + 140, 44));
  std::array<uint8_t, 12> overwrite{};
  overwrite.fill(0xe3);
  REQUIRE(p.Copy(a.base + 40, overwrite.data(), overwrite.size()));
  REQUIRE(p.Finish());
  REQUIRE(p.Read(a, ah));
  REQUIRE(p.Read(b, bh));
  IndexedPair::Cache::Snapshot out{};
  REQUIRE(p.indexed.ReadCurrent(p.draw, ah, a, 71, &out));
  CHECK(out.bytes[39] == p.bytes[39]);
  CHECK(out.bytes[40] == 0xe3);
  CHECK(out.bytes[51] == 0xe3);
  CHECK(out.bytes[52] == p.bytes[52]);
  const auto c = p.indexed.indexed_census();
  CHECK(c.candidate_visits == 5);
  CHECK(c.first_touches == 2);
  CHECK(c.finish_visits == 2);
}

REX_TEST_CASE(
    "Retained clear indexed cannot combine partial transactions or revive stale pending bytes",
    "[gpu]") {
  IndexedPair p;
  const IndexedPair::Cache::Key key{7, 4096, 3, 84};
  const auto h = p.Register(key);
  REQUIRE(p.Begin(900));
  REQUIRE(p.Copy(key.base, p.bytes.data(), 42));
  SECTION("ordinary partial finish") {
    REQUIRE(p.Finish());
  }
  SECTION("failed finish") {
    CHECK_FALSE(p.Finish(false));
  }
  SECTION("nested begin aborts globally") {
    CHECK_FALSE(p.Begin(901));
  }
  SECTION("invalid source aborts globally") {
    CHECK_FALSE(p.Copy(key.base, nullptr, 84));
  }
  SECTION("invalid physical range aborts globally") {
    CHECK_FALSE(p.Copy(IndexedPair::Cache::kBufferBytes - 1, p.bytes.data(), 2));
  }
  CHECK_FALSE(p.Read(key, h));
  REQUIRE(p.Begin(902));
  REQUIRE(p.Finish());  // Empty successful transaction must not republish pending bytes.
  CHECK_FALSE(p.Read(key, h));
  REQUIRE(p.Begin(903));
  REQUIRE(p.Copy(key.base + 42, p.bytes.data() + 42, 42));
  REQUIRE(p.Finish());
  CHECK_FALSE(p.Read(key, h));
  REQUIRE(p.Begin(904));
  REQUIRE(p.Copy(key.base, p.bytes.data(), 84));
  REQUIRE(p.Finish());
  REQUIRE(p.Read(key, h));
}

REX_TEST_CASE(
    "Retained clear indexed preserves global failure invalidation and lazy adjacent-page checks",
    "[gpu]") {
  IndexedPair p;
  const IndexedPair::Cache::Key a{7, 4096, 3, 84}, b{7, 8192, 7, 84};
  const auto ah = p.Register(a), bh = p.Register(b);
  REQUIRE(p.Begin(900));
  REQUIRE(p.Copy(a.base, p.bytes.data(), 84));
  REQUIRE(p.Copy(b.base, p.bytes.data(), 84));
  REQUIRE(p.Finish());
  bool global_failure = false;
  SECTION("successful nonoverlap does not demote untouched publication") {
    REQUIRE(p.Begin(901));
    REQUIRE(p.Copy(a.base + 100, p.bytes.data(), 4));
    REQUIRE(p.Finish());
  }
  SECTION("nested begin invalidates untouched publication too") {
    REQUIRE(p.Begin(901));
    REQUIRE(p.Copy(a.base, p.bytes.data(), 1));
    CHECK_FALSE(p.Begin(902));
    global_failure = true;
  }
  SECTION("bad copy invalidates untouched publication too") {
    REQUIRE(p.Begin(901));
    CHECK_FALSE(p.Copy(a.base, nullptr, 1));
    global_failure = true;
  }
  CHECK(p.Read(b, bh) == !global_failure);
  CHECK_FALSE(p.Read(a, ah, 72));  // Adjacent buffer page writes still reject lazily.
  CHECK_FALSE(p.Read(a, ah));
}

REX_TEST_CASE(
    "Retained clear indexed handles every slot broad uploads and repeated FIFO replacement",
    "[gpu]") {
  IndexedPair p;
  std::array<IndexedPair::Cache::Key, 256> keys{};
  std::array<IndexedPair::Cache::Handle, 256> handles{};
  for (uint32_t i = 0; i < 256; ++i) {
    // Descending insertion exercises shifts; overlapping windows exercise a
    // broad copy matching all slots including the highest active slot255.
    keys[i] = {7, 4096 + (255 - i) * 8, 3 + i, 84};
    handles[i] = p.Register(keys[i]);
  }
  REQUIRE(p.Begin(900));
  REQUIRE(p.Copy(4096, p.bytes.data(), p.bytes.size()));
  REQUIRE(p.Finish());
  for (uint32_t i = 0; i < 256; ++i)
    REQUIRE(p.Read(keys[i], handles[i]));
  CHECK(p.indexed.indexed_census().candidate_visits == 256);
  CHECK(p.indexed.indexed_census().first_touches == 256);
  CHECK(p.indexed.indexed_census().finish_visits == 256);
  for (uint32_t i = 0; i < 256; ++i) {
    const auto key = HistoryKey(300 + i);
    REQUIRE(p.Register(key).slot == i);
  }
  for (uint32_t i = 0; i < 256; ++i)
    CHECK_FALSE(p.Read(keys[i], handles[i]));
  CHECK(p.indexed.indexed_census().invariant_failures == 0);
}

REX_TEST_CASE(
    "Retained clear indexed lifecycle and mode transitions retire pending state with monotonic "
    "identities",
    "[gpu]") {
  IndexedPair p;
  IndexedPair::Cache::Key key{7, 4096, 3, 84};
  auto h = p.Register(key);
  REQUIRE(p.Begin(900));
  REQUIRE(p.Copy(key.base, p.bytes.data(), 84));
  SECTION("cache reset during pending upload") {
    for (auto* c : {&p.dense, &p.indexed})
      c->Clear(IndexedPair::Cache::ClearReason::kCacheReset);
  }
  SECTION("mode disable and re-enable during pending upload") {
    p.indexed.SetIndexedUploads(false);
    p.indexed.SetIndexedUploads(true);
    p.dense.Clear(IndexedPair::Cache::ClearReason::kFeatureChange);
    p.dense.Clear(IndexedPair::Cache::ClearReason::kFeatureChange);
  }
  SECTION("capacity shrink disables indexed mode") {
    for (auto* c : {&p.dense, &p.indexed})
      c->SetCapacity256(false);
    CHECK_FALSE(p.indexed.indexed_uploads());
    p.indexed.SetIndexedUploads(true);
    CHECK_FALSE(p.indexed.indexed_uploads());
  }
  SECTION("new buffer lifetime") {
    for (auto* c : {&p.dense, &p.indexed})
      REQUIRE(c->BindBuffer(8));
    key.buffer_generation = 8;
  }
  CHECK_FALSE(p.Finish());
  CHECK_FALSE(p.Read(key, h));
  p.draw = p.dense.BeginDraw(101);
  REQUIRE(p.draw == p.indexed.BeginDraw(101));
  h = p.Register(key);
  REQUIRE(p.Begin(901));
  REQUIRE(p.Finish());
  CHECK_FALSE(p.Read(key, h));
  REQUIRE(p.Begin(902));
  REQUIRE(p.Copy(key.base, p.bytes.data(), 84));
  REQUIRE(p.Finish());
  REQUIRE(p.Read(key, h));
}

REX_TEST_CASE(
    "Retained clear indexed deterministic mixed stream matches dense proof bytes and reasons",
    "[gpu]") {
  IndexedPair p;
  std::array<IndexedPair::Cache::Key, 6> keys{};
  std::array<IndexedPair::Cache::Handle, 6> handles{};
  for (uint32_t i = 0; i < keys.size(); ++i) {
    keys[i] = {7, 4096 + i * 128, i + 3, 84};
    handles[i] = p.Register(keys[i]);
  }
  uint32_t random = 0x9e3779b9;
  for (uint32_t step = 0; step < 96; ++step) {
    random = random * 1664525u + 1013904223u;
    const uint32_t selected = random % keys.size();
    REQUIRE(p.Begin(1000 + step));
    const uint32_t mode = (random >> 8) % 5;
    if (mode == 0)
      REQUIRE(p.Copy(keys[selected].base, p.bytes.data(), 84));
    if (mode == 1)
      REQUIRE(p.Copy(keys[selected].base + 42, p.bytes.data(), 42));
    if (mode == 2) {
      REQUIRE(p.Copy(keys[selected].base, p.bytes.data(), 50));
      REQUIRE(p.Copy(keys[selected].base + 40, p.bytes.data() + 100, 44));
    }
    if (mode == 3)
      REQUIRE(p.Copy(0, p.bytes.data(), 84));
    CHECK(p.Finish(step % 11 != 0) == (step % 11 != 0));
    for (uint32_t i = 0; i < keys.size(); ++i)
      p.Read(keys[i], handles[i]);
  }
  CHECK(p.indexed.indexed_census().invariant_failures == 0);
}

REX_TEST_CASE(
    "Retained clear indexed sparse accounting has zero prepare visits and exact touched finish",
    "[gpu]") {
  IndexedPair p;
  const IndexedPair::Cache::Key key{7, 4096, 3, 84};
  p.Register(key);
  REQUIRE(p.Begin(900));
  REQUIRE(p.Copy(0, p.bytes.data(), 84));
  REQUIRE(p.Finish());
  CHECK(p.indexed.indexed_census().candidate_visits == 0);
  CHECK(p.indexed.indexed_census().finish_visits == 0);
  REQUIRE(p.Begin(901));
  REQUIRE(p.Copy(key.base, p.bytes.data(), 42));
  REQUIRE(p.Copy(key.base + 42, p.bytes.data() + 42, 42));
  REQUIRE(p.Finish());
  const auto c = p.indexed.indexed_census();
  CHECK(c.begin_calls == 2);
  CHECK(c.copy_calls == 3);
  CHECK(c.candidate_visits == 2);
  CHECK(c.first_touches == 1);
  CHECK(c.finish_calls == 2);
  CHECK(c.finish_visits == 1);
  CHECK(c.lookup_comparisons == 3);
  CHECK(p.indexed.capacity_census().upload_prepare_slots == 0);
  CHECK(p.dense.capacity_census().upload_prepare_slots == 512);
  CHECK(p.indexed.indexed_census() == c);
}

REX_TEST_CASE(
    "Retained clear indexed upload and draw serial boundaries cannot revive older transaction",
    "[gpu]") {
  IndexedPair p;
  const IndexedPair::Cache::Key key{7, 4096, 3, 84};
  const auto h = p.Register(key);
  REQUIRE(p.Begin(UINT64_MAX));
  REQUIRE(p.Copy(key.base, p.bytes.data(), 84));
  REQUIRE(p.Finish());
  REQUIRE(p.Read(key, h));
  CHECK_FALSE(p.Begin(1));
  CHECK_FALSE(p.Read(key, h));
  for (auto* c : {&p.dense, &p.indexed})
    REQUIRE(c->EndDraw(p.draw));
  p.draw = p.dense.BeginDraw(UINT64_MAX);
  REQUIRE(p.draw == p.indexed.BeginDraw(UINT64_MAX));
  for (auto* c : {&p.dense, &p.indexed}) {
    REQUIRE(c->EndDraw(p.draw));
    CHECK(c->BeginDraw(1).serial == 0);
    CHECK_FALSE(c->BindBuffer(7));
  }
  CHECK(p.dense.census() == p.indexed.census());
}

REX_TEST_CASE(
    "Retained clear indexed switchback preserves dense-only capacity telemetry invariants",
    "[gpu]") {
  Fixture f(true, false, true);
  f.Publish();
  const auto before = f.cache.capacity_census();
  f.cache.SetIndexedUploads(true);
  f.draw = f.cache.BeginDraw(101);
  f.handle = f.cache.Register(f.key);
  REQUIRE(f.cache.BeginUpload(901));
  REQUIRE(f.cache.ObserveCopiedBytes(f.key.base, f.staging.data(), 84));
  REQUIRE(f.cache.FinishUpload(true, f.sequences));
  CHECK(f.cache.capacity_census() == before);
  CHECK(f.cache.indexed_census().candidate_visits == 1);
  f.cache.SetIndexedUploads(false);
  f.draw = f.cache.BeginDraw(102);
  f.handle = f.cache.Register(f.key);
  REQUIRE(f.cache.BeginUpload(902));
  REQUIRE(f.cache.ObserveCopiedBytes(f.key.base, f.staging.data(), 84));
  REQUIRE(f.cache.FinishUpload(true, f.sequences));
  const auto after = f.cache.capacity_census();
  CHECK(after.registration_calls == 2);
  CHECK(after.registration_slots == 512);
  CHECK(after.upload_prepare_calls == 2);
  CHECK(after.upload_prepare_slots == 512);
  CHECK(after.copy_scan_calls == 2);
  CHECK(after.copy_scan_slots == 512);
  CHECK(after.upload_finish_calls == 2);
  CHECK(after.upload_finish_slots == 512);
}
