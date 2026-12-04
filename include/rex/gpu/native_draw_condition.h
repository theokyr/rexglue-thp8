/**
 * @file        rex/gpu/native_draw_condition.h
 * @brief       Native draw query condition admission (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <cstdint>

namespace rex::gpu {

// The PM4 bin predicate is resolved by ExecutePacketType3 before dispatch or
// enqueue. A true parser_admitted is proof from that path, not permission to
// evaluate mutable bin state again on the issue thread. Unknown callers fail.
// Packet viz bits 0..5 select an ID only; use bit 8 and every unknown bit fail.
constexpr bool NativeDrawPacketQueryInert(bool parser_admitted,
                                          uint32_t packet_viz_query) noexcept {
  return parser_admitted && (packet_viz_query & ~uint32_t{0x3F}) == 0;
}

// PA_SC_VIZ_QUERY bits 1..6 are an inert ID with enable bit 0 clear. Both
// kill bits 7/8 and all reserved bits fail, as does any active backend query.
// "Unconditional" at the native callback means no UNRESOLVED condition or
// query effect remains after host admission, not that the packet lacked a
// predicate bit originally. This helper never reads or reevaluates bin state.
constexpr bool NativeDrawQueryInert(bool parser_admitted, uint32_t packet_viz_query,
                                    uint32_t pa_sc_viz_query, bool active_backend_query) noexcept {
  return NativeDrawPacketQueryInert(parser_admitted, packet_viz_query) &&
         (pa_sc_viz_query & ~uint32_t{0x7E}) == 0 && !active_backend_query;
}

}  // namespace rex::gpu
