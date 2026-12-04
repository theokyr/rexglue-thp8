/**
 * @file        tests/unit/gpu/native_residency_test.cpp
 * @brief       Shared memory write sequencing for the native residency path (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "rex_test.h"

#include <utility>
#include <vector>

#include "fake_title_context.h"
#include "gpu/xenos/shared_memory.h"
#include "test_memory.h"

namespace {

using rex::test::FakeTitleContext;

struct Fixture {
  Fixture() { rex::test::ReleaseTestMemory(); }
  ~Fixture() { rex::test::ReleaseTestMemory(); }
};

class SequencedSharedMemory final : public rex::gpu::SharedMemory {
 public:
  explicit SequencedSharedMemory(FakeTitleContext& title) : SharedMemory(title, title) {
    InitializeCommon();
  }

  bool fail_unwatched = false;
  rex::u32 unwatched_uploads = 0;

 protected:
  bool UploadRanges(const std::vector<std::pair<rex::u32, rex::u32>>& ranges) override {
    for (const auto& [start, count] : ranges) {
      MarkRangeValid(start << GetPageSizeLog2(), count << GetPageSizeLog2(), false);
    }
    return true;
  }

  bool UploadRangeUnwatchedImpl(rex::u32, rex::u32, const void*) override {
    ++unwatched_uploads;
    return !fail_unwatched;
  }
};

}  // namespace

REX_TEST_CASE_METHOD(Fixture, "unwatched uploads stamp a newer write sequence", "[gpu][thp8]") {
  auto& memory = rex::test::GetTestMemory();
  FakeTitleContext title(memory);
  SequencedSharedMemory shared(title);
  const rex::u8 bytes[64] = {};

  constexpr rex::u32 kStart = 0x20000;
  CHECK(shared.MaxWriteSeq(kStart, sizeof(bytes)) == 0);
  rex::u64 first = 0;
  REQUIRE(shared.UploadRangeUnwatched(kStart, sizeof(bytes), bytes, &first));
  CHECK(first != 0);
  CHECK(shared.MaxWriteSeq(kStart, sizeof(bytes)) == first);

  // An overlapping window's upload moves the sequence past the first window's.
  rex::u64 second = 0;
  REQUIRE(shared.UploadRangeUnwatched(kStart + 32, sizeof(bytes), bytes, &second));
  CHECK(second > first);
  CHECK(shared.MaxWriteSeq(kStart, sizeof(bytes)) == second);
  CHECK(shared.unwatched_uploads == 2);
}

REX_TEST_CASE_METHOD(Fixture, "emulated and GPU writes stamp the pages they touch", "[gpu][thp8]") {
  auto& memory = rex::test::GetTestMemory();
  FakeTitleContext title(memory);
  SequencedSharedMemory shared(title);
  const rex::u8 bytes[16] = {};

  constexpr rex::u32 kStart = 0x40000;
  rex::u64 native = 0;
  REQUIRE(shared.UploadRangeUnwatched(kStart, sizeof(bytes), bytes, &native));
  REQUIRE(shared.RequestRange(kStart, 0x1000));
  const rex::u64 after_request = shared.MaxWriteSeq(kStart, sizeof(bytes));
  CHECK(after_request > native);

  shared.RangeWrittenByGPU(kStart, 0x1000);
  CHECK(shared.MaxWriteSeq(kStart, sizeof(bytes)) > after_request);

  // A disjoint page keeps its sequence.
  CHECK(shared.MaxWriteSeq(kStart + 0x10000, 4) == 0);
}

REX_TEST_CASE_METHOD(Fixture, "a failed unwatched upload still stamps but returns no sequence",
                     "[gpu][thp8]") {
  auto& memory = rex::test::GetTestMemory();
  FakeTitleContext title(memory);
  SequencedSharedMemory shared(title);
  const rex::u8 bytes[16] = {};

  shared.fail_unwatched = true;
  rex::u64 sequence = 0;
  CHECK_FALSE(shared.UploadRangeUnwatched(0x60000, sizeof(bytes), bytes, &sequence));
  CHECK(sequence == 0);
  CHECK(shared.MaxWriteSeq(0x60000, sizeof(bytes)) != 0);
  CHECK_FALSE(shared.UploadRangeUnwatched(rex::gpu::SharedMemory::kBufferSize - 4, 16, bytes));
}
