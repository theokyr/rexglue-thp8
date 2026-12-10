/**
 * @file        tests/unit/kernel/xma_output_valid_test.cpp
 * @brief       A drained XMA output ring stays valid when a Work writes nothing (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

// THP8 (issues #7, #16): the title reads "output read == write, valid bit clear" as a full ring
// and plays all of it. A Work on a context whose ring the title has drained and whose input is
// dry wrote nothing yet cleared the bit, so the title replayed the stale ring on every kick.

#include "rex_test.h"

#include "kernel/xma/context.h"
#include "kernel/xma/xma_tap.h"

#include "test_memory.h"

using rex::kernel::XMA_CONTEXT_DATA;
using rex::kernel::XMAContext;

namespace {

constexpr u32 kOutputPhysical = 0x01200000;
constexpr u32 kInputPhysical = 0x01300000;

// The title has consumed everything the context wrote (read == write) and every input buffer is
// consumed: a sound whose data ran out, or a stream waiting for its next packet.
XMA_CONTEXT_DATA DrainedStarvedContext(u32 offset) {
  static const u8 zero[sizeof(XMA_CONTEXT_DATA)] = {};
  XMA_CONTEXT_DATA data(zero);
  data.input_buffer_0_ptr = kInputPhysical;
  data.input_buffer_0_packet_count = 1;
  data.input_buffer_0_valid = 0;
  data.input_buffer_1_ptr = kInputPhysical + 0x800;
  data.input_buffer_1_packet_count = 1;
  data.input_buffer_1_valid = 0;
  data.current_buffer = 0;
  data.input_buffer_read_offset = XMAContext::kBitsPerPacketHeader;
  data.output_buffer_ptr = kOutputPhysical;
  data.output_buffer_block_count = 8;
  data.output_buffer_read_offset = offset;
  data.output_buffer_write_offset = offset;
  data.output_buffer_valid = 1;
  data.subframe_decode_count = 1;
  return data;
}

XMA_CONTEXT_DATA WorkOnce(XMAContext& context, u8* context_ptr) {
  context.SetEnabled(true);
  REQUIRE(context.Work());
  return XMA_CONTEXT_DATA(context_ptr);
}

}  // namespace

REX_TEST_CASE("a drained XMA output ring stays valid when the context has no input",
              "[kernel][xma]") {
  auto& memory = rex::test::GetTestMemory();
  const u32 guest = memory.SystemHeapAlloc(sizeof(XMA_CONTEXT_DATA), 0x100);
  REQUIRE(guest != 0);
  auto* context_ptr = memory.TranslateVirtual<u8*>(guest);

  XMAContext context;
  REQUIRE(context.Setup(7, &memory, guest) == 0);
  context.SetAllocated(true);

  for (u32 offset : {0u, 3u, 7u}) {
    XMA_CONTEXT_DATA data = DrainedStarvedContext(offset);
    data.Store(context_ptr);
    XMA_CONTEXT_DATA after = WorkOnce(context, context_ptr);
    CHECK(after.output_buffer_valid == 1);  // empty, not full: the title reads nothing
    CHECK(after.output_buffer_write_offset == offset);
    CHECK(after.output_buffer_read_offset == offset);

    // Kicked again while still dry: still empty.
    after = WorkOnce(context, context_ptr);
    CHECK(after.output_buffer_valid == 1);
  }

  memory.SystemHeapFree(guest);
}

REX_TEST_CASE("an XMA context stopped on invalid input leaves its drained ring valid",
              "[kernel][xma]") {
  auto& memory = rex::test::GetTestMemory();
  const u32 guest = memory.SystemHeapAlloc(sizeof(XMA_CONTEXT_DATA), 0x100);
  REQUIRE(guest != 0);
  auto* context_ptr = memory.TranslateVirtual<u8*>(guest);

  XMA_CONTEXT_DATA data = DrainedStarvedContext(2);
  data.input_buffer_0_packet_count = 0;  // valid but no packet: the invalid input path
  data.input_buffer_0_valid = 1;
  data.input_buffer_1_packet_count = 4;
  data.Store(context_ptr);

  XMAContext context;
  REQUIRE(context.Setup(8, &memory, guest) == 0);
  context.SetAllocated(true);
  XMA_CONTEXT_DATA after = WorkOnce(context, context_ptr);
  CHECK(after.error_status == 4);
  CHECK(after.output_buffer_valid == 1);

  memory.SystemHeapFree(guest);
}

REX_TEST_CASE("apu.xma_tap.legacy_output_valid restores the stale ring replay for A/B runs",
              "[kernel][xma]") {
  auto& memory = rex::test::GetTestMemory();
  const u32 guest = memory.SystemHeapAlloc(sizeof(XMA_CONTEXT_DATA), 0x100);
  REQUIRE(guest != 0);
  auto* context_ptr = memory.TranslateVirtual<u8*>(guest);

  auto& legacy = rex::kernel::GetXmaTapSettings().legacy_output_valid;
  REQUIRE(legacy.Set(true));

  XMAContext context;
  REQUIRE(context.Setup(9, &memory, guest) == 0);
  context.SetAllocated(true);
  XMA_CONTEXT_DATA data = DrainedStarvedContext(5);
  data.Store(context_ptr);
  XMA_CONTEXT_DATA after = WorkOnce(context, context_ptr);
  CHECK(after.output_buffer_valid == 0);  // the title takes this as a full ring

  REQUIRE(legacy.Set(false));
  memory.SystemHeapFree(guest);
}
