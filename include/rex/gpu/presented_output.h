/**
 * @file        rex/gpu/presented_output.h
 * @brief       Receipts for presented compositions (THP8, fork 7bc08fd6 + the declaration half of
 *              9f8367b6)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <cstddef>
#include <vector>

#include <rex/types.h>

namespace rex::gpu {

/** A receipt for queue presentation, not physical scanout. */
enum class PresentedStatus : u8 { kPresented, kSuboptimal };

/** The geometry of the last queue-presented composition, including ordinary frames. */
struct PresentedGeometry {
  u64 generation = 0;
  u64 guest_refresh_generation = 0;
  u32 surface_width = 0, surface_height = 0;
  u32 output_width = 0, output_height = 0;
  u32 source_width = 0, source_height = 0;
  u32 display_aspect_x = 0, display_aspect_y = 0;
  i32 content_x = 0, content_y = 0;
  u32 content_width = 0, content_height = 0;
  bool has_guest_output = false;
  PresentedStatus status = PresentedStatus::kPresented;
};

/** An RGBA8 image read back from a presented composition. */
struct PresentedImage {
  u32 width = 0;
  u32 height = 0;
  size_t stride = 0;
  std::vector<u8> data;
};

}  // namespace rex::gpu
