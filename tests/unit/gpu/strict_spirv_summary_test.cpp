/**
 * @file        tests/unit/gpu/strict_spirv_summary_test.cpp
 * @brief       Strict SPIR-V summary gate (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "rex_test.h"

#include <cstdint>
#include <limits>
#include "gpu/xenos/pipeline/shader/strict_spirv_summary.h"

namespace {
using rex::u32;
using rex::u64;
using rex::gpu::StrictSpirvSummaryGate;
}  // namespace

REX_TEST_CASE("Strict summary samples its clock only at bounded submission opportunities",
              "[gpu][strict-spirv-summary]") {
  StrictSpirvSummaryGate gate;
  u32 clock_reads = 0;
  u64 now = 0;
  auto clock = [&] {
    ++clock_reads;
    return now;
  };
  CHECK(gate.OnSubmission(clock));
  for (u32 i = 2; i < 60; ++i)
    CHECK_FALSE(gate.OnSubmission(clock));
  CHECK(clock_reads == 1);
  now = 999;
  CHECK_FALSE(gate.OnSubmission(clock));  // Submission 60: too early.
  CHECK(clock_reads == 2);
  CHECK(gate.reports() == 1);
  now = 1000;
  for (u32 i = 61; i < 120; ++i)
    CHECK_FALSE(gate.OnSubmission(clock));
  CHECK(gate.OnSubmission(clock));
  CHECK(clock_reads == 3);
  CHECK(gate.reports() == 2);
}

REX_TEST_CASE("Strict summary counts publications rather than elapsed opportunities",
              "[gpu][strict-spirv-summary]") {
  StrictSpirvSummaryGate gate;
  u64 now = 7000;
  auto clock = [&] { return now; };
  REQUIRE(gate.OnSubmission(clock));
  for (u32 i = 2; i <= 600; ++i)
    CHECK_FALSE(gate.OnSubmission(clock));
  CHECK(gate.reports() == 1);
  now = 8000;
  for (u32 i = 601; i < 660; ++i)
    CHECK_FALSE(gate.OnSubmission(clock));
  CHECK(gate.OnSubmission(clock));
}

REX_TEST_CASE("Strict summary rejects regressing clock without shifting the last publication",
              "[gpu][strict-spirv-summary]") {
  StrictSpirvSummaryGate gate;
  u64 now = 5000;
  auto clock = [&] { return now; };
  REQUIRE(gate.OnSubmission(clock));
  now = 4000;
  for (u32 i = 2; i <= 60; ++i)
    CHECK_FALSE(gate.OnSubmission(clock));
  now = 5999;
  for (u32 i = 61; i <= 120; ++i)
    CHECK_FALSE(gate.OnSubmission(clock));
  now = 6000;
  for (u32 i = 121; i < 180; ++i)
    CHECK_FALSE(gate.OnSubmission(clock));
  CHECK(gate.OnSubmission(clock));
  CHECK(gate.reports() == 2);
}

REX_TEST_CASE("Strict summary stops clock work after exactly 128 publications",
              "[gpu][strict-spirv-summary]") {
  StrictSpirvSummaryGate gate;
  u32 clock_reads = 0;
  auto clock = [&] { return u64(++clock_reads) * 1000; };
  u32 published = 0;
  for (u32 i = 0; i < 60 * 200; ++i)
    published += gate.OnSubmission(clock);
  CHECK(published == 128);
  CHECK(gate.reports() == 128);
  CHECK(clock_reads == 128);
}

REX_TEST_CASE("Strict summary interval arithmetic cannot wrap at uint64 limit",
              "[gpu][strict-spirv-summary]") {
  StrictSpirvSummaryGate gate;
  u64 now = std::numeric_limits<u64>::max() - 999;
  auto clock = [&] { return now; };
  REQUIRE(gate.OnSubmission(clock));
  now = std::numeric_limits<u64>::max();
  for (u32 i = 2; i <= 60; ++i)
    CHECK_FALSE(gate.OnSubmission(clock));
  now = 0;
  for (u32 i = 61; i <= 120; ++i)
    CHECK_FALSE(gate.OnSubmission(clock));
  CHECK(gate.reports() == 1);
}
