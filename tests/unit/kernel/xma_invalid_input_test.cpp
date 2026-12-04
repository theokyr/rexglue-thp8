/**
 * @file        tests/unit/kernel/xma_invalid_input_test.cpp
 * @brief       An XMA context with a valid but empty input buffer reports error 4 and stops (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

// THP8: 108,085 "Invalid packet index" lines in 315 ms on one context. The context must
// report the error once, consume the buffer and stop, not decode it again in a loop.

#include "rex_test.h"

#include "kernel/xma/context.h"

#include "test_memory.h"

using rex::kernel::XMA_CONTEXT_DATA;
using rex::kernel::XMAContext;

namespace {

constexpr u32 kOutputPhysical = 0x01000000;
constexpr u32 kInputPhysical = 0x01100000;

XMA_CONTEXT_DATA EmptyInputContext() {
  static const u8 zero[sizeof(XMA_CONTEXT_DATA)] = {};
  XMA_CONTEXT_DATA data(zero);
  data.input_buffer_0_ptr = kInputPhysical;
  data.input_buffer_0_packet_count = 0;  // valid, but no packet
  data.input_buffer_0_valid = 1;
  // The other buffer still carries its packet count from the last stream but is free (consumed):
  // with both counts zero the context is consume-only and Decode never runs.
  data.input_buffer_1_ptr = kInputPhysical + 0x8000;
  data.input_buffer_1_packet_count = 4;
  data.input_buffer_1_valid = 0;
  data.current_buffer = 0;
  data.input_buffer_read_offset = XMAContext::kBitsPerPacketHeader;
  data.output_buffer_ptr = kOutputPhysical;
  data.output_buffer_block_count = 8;
  data.output_buffer_valid = 1;
  data.subframe_decode_count = 1;
  return data;
}

}  // namespace

REX_TEST_CASE("an XMA context with a valid but empty input buffer reports error 4 and stops",
              "[kernel][xma]") {
  auto& memory = rex::test::GetTestMemory();
  const u32 guest = memory.SystemHeapAlloc(sizeof(XMA_CONTEXT_DATA), 0x100);
  REQUIRE(guest != 0);
  auto* context_ptr = memory.TranslateVirtual<u8*>(guest);

  XMA_CONTEXT_DATA data = EmptyInputContext();
  data.Store(context_ptr);

  XMAContext context;
  REQUIRE(context.Setup(5, &memory, guest) == 0);
  context.SetAllocated(true);
  context.SetEnabled(true);
  REQUIRE(context.Work());  // returns: before the fix this call looped on the same buffer

  XMA_CONTEXT_DATA after(context_ptr);
  CHECK(after.error_status == 4);
  CHECK(after.error_set == 1);
  CHECK(after.input_buffer_0_valid == 0);  // the empty buffer is consumed: the title sees it free
  CHECK(context.IsInvalidInputLatched());

  // Kicked again with nothing changed: stays stopped.
  context.SetEnabled(true);
  REQUIRE(context.Work());
  CHECK(context.IsInvalidInputLatched());

  // The title re-arms the input (a new buffer, still empty here): the latch lets go, and the same
  // error is reported again.
  XMA_CONTEXT_DATA rearmed(context_ptr);
  rearmed.input_buffer_0_ptr = kInputPhysical + 0x10000;
  rearmed.input_buffer_0_valid = 1;
  rearmed.current_buffer = 0;
  rearmed.input_buffer_read_offset = XMAContext::kBitsPerPacketHeader;
  rearmed.output_buffer_valid = 1;
  rearmed.Store(context_ptr);
  CHECK(XMAContext::InputSignature(rearmed) != XMAContext::InputSignature(after));
  context.SetEnabled(true);
  REQUIRE(context.Work());
  XMA_CONTEXT_DATA again(context_ptr);
  CHECK(again.input_buffer_0_valid == 0);
  CHECK(context.IsInvalidInputLatched());

  // Cleared by the title (XMA context reset): no latch.
  context.Clear();
  CHECK_FALSE(context.IsInvalidInputLatched());
  memory.SystemHeapFree(guest);
}
