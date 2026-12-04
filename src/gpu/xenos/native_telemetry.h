/**
 * @file        gpu/xenos/native_telemetry.h
 * @brief       Native residency diagnostic bookkeeping (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <rex/types.h>

#include "gpu/xenos/xenos_export.h"

/**
 * THP8 (a4fe91a1): diagnostic bookkeeping for the native residency work. It answers how much
 * unique vertex data a frame references, how much RequestRange traffic is vertex versus texture,
 * and whether any resolve writes a range a vertex fetch later reads.
 *
 * Every entry point runs on the command processor thread, only inside a gpu.xenos.native_stats
 * check at the call site, so with the setting off nothing here is touched. Unsynchronized.
 */
namespace rex::gpu::native_telemetry {

REX_GPU_XENOS_API void NoteVertexRange(u32 start, u32 length);
REX_GPU_XENOS_API void NoteIndexRange(u32 start, u32 length);
REX_GPU_XENOS_API void NoteTextureRange(u32 start, u32 length);
REX_GPU_XENOS_API void NoteResolveDestination(u32 start, u32 length);

/**
 * Publishes the per frame derived counters (unique vertex bytes, shared page overlaps) and logs
 * the about 1 Hz summary line. Called from the swap handler after the swap was issued.
 *
 * @param cp_drain_us The drain measured for the frame that just ended, or -1 when unmeasured.
 */
REX_GPU_XENOS_API void EndFrame(i64 cp_drain_us);

}  // namespace rex::gpu::native_telemetry
