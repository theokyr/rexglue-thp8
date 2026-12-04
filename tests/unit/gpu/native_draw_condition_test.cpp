/**
 * @file        tests/unit/gpu/native_draw_condition_test.cpp
 * @brief       Native draw query condition (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "rex_test.h"

#include <rex/gpu/native_draw_condition.h>

using rex::gpu::NativeDrawPacketQueryInert;
using rex::gpu::NativeDrawQueryInert;

REX_TEST_CASE("Native draw query admits only resolved parser paths and inert IDs", "[gpu]") {
  for (uint32_t packet_id = 0; packet_id < 64; ++packet_id) {
    CHECK(NativeDrawPacketQueryInert(true, packet_id));
    CHECK_FALSE(NativeDrawPacketQueryInert(false, packet_id));
    for (uint32_t raster_id = 0; raster_id < 64; ++raster_id) {
      const uint32_t raster = raster_id << 1;
      CHECK(NativeDrawQueryInert(true, packet_id, raster, false));
      CHECK_FALSE(NativeDrawQueryInert(false, packet_id, raster, false));
      CHECK_FALSE(NativeDrawQueryInert(true, packet_id, raster, true));
    }
  }
}

REX_TEST_CASE("Native draw query rejects every effect or unknown bit independently", "[gpu]") {
  for (uint32_t bit = 0; bit < 32; ++bit) {
    const uint32_t value = uint32_t{1} << bit;
    CHECK(NativeDrawPacketQueryInert(true, value) == (bit < 6));
    CHECK(NativeDrawQueryInert(true, value, 0, false) == (bit < 6));
    CHECK(NativeDrawQueryInert(true, 0, value, false) == (bit >= 1 && bit <= 6));
    // An ID must not hide one unsupported bit.
    if (bit >= 6)
      CHECK_FALSE(NativeDrawQueryInert(true, 0x3F | value, 0x7E, false));
    if (bit == 0 || bit >= 7)
      CHECK_FALSE(NativeDrawQueryInert(true, 0x3F, 0x7E | value, false));
  }
  CHECK_FALSE(NativeDrawQueryInert(true, UINT32_MAX, UINT32_MAX, false));
  CHECK_FALSE(NativeDrawQueryInert(false, 0, 0, false));
}
