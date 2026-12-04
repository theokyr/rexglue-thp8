/**
 * @file        codegen/synced_locals_test.cpp
 * @brief       Tests for synced_locals: line classification, dataflow and rewrite
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include <catch2/catch_test_macros.hpp>

#include <string>
#include <vector>

#include <format>

#include "codegen/synced_locals.h"

using namespace rex::codegen;
namespace sf = rex::codegen::synced_field;

namespace {

/// A function in the emitter's synced-mode shape: one marker line per guest
/// instruction, each followed by its statements.
std::string Fn(std::string_view name, const std::vector<std::vector<std::string>>& insns,
               uint32_t base) {
  std::string s = std::format("DEFINE_REX_FUNC({}) {{\n\tREX_FUNC_PROLOGUE();\n\x1d" "B\n", name);
  uint32_t addr = base;
  for (const auto& insn : insns) {
    s += std::format("\x1e{:08X}\n", addr);
    for (const auto& line : insn)
      s += line + "\n";
    addr += 4;
  }
  s += "\x1d" "E\n}\n\n";
  return s;
}

bool Contains(const std::string& hay, std::string_view needle) {
  return hay.find(needle) != std::string::npos;
}

}  // namespace

TEST_CASE("synced_locals classifies the emitter's statement shapes", "[codegen][synced_locals]") {
  SECTION("an integer compare fully writes its field and reads only XER.SO") {
    auto e = ClassifySyncedLine("\t__LCR6__.compare<uint32_t>(ctx.r11.u32, 0, __LXER__);");
    CHECK(e.kills == sf::CrField(6));
    CHECK(e.reads == sf::kXso);
    CHECK(e.mentioned == (sf::CrField(6) | sf::kXer));
  }
  SECTION("a conditional branch reads one CR bit") {
    auto e = ClassifySyncedLine("\tif (!__LCR6__.gt) goto loc_823572B0;");
    CHECK(e.reads == sf::CrBit(6, 1));
    CHECK(e.kills == 0);
    CHECK(e.gens == 0);
  }
  SECTION("stwcx.'s lt / gt / eq writes are bit kills; SO is left alone") {
    CHECK(ClassifySyncedLine("\t__LCR0__.lt = 0;").kills == sf::CrBit(0, 0));
    auto eq = ClassifySyncedLine(
        "\t__LCR0__.eq = reinterpret_cast<std::atomic<uint32_t>*>(REX_RAW_ADDR(ea))->"
        "compare_exchange_strong(ctx.reserved.u32, 1u, std::memory_order_acq_rel);");
    CHECK(eq.kills == sf::CrBit(0, 2));
    CHECK((eq.reads & sf::CrBit(0, 3)) == 0);
  }
  SECTION("mtctr kills ctr, bdnz reads and writes it") {
    CHECK(ClassifySyncedLine("\t__LCTR__.u64 = ctx.r11.u64;").kills == sf::kCtr);
    auto dec = ClassifySyncedLine("\t--__LCTR__.u64;");
    CHECK(dec.reads == sf::kCtr);
    CHECK(dec.gens == sf::kCtr);
    CHECK(dec.kills == 0);
  }
  SECTION("XER bit writes: srawi kills CA, adde reads and writes it") {
    auto sraw = ClassifySyncedLine(
        "\t__LXER__.ca = (ctx.r3.s32 < 0) & ((ctx.r3.u32 & 0x3) != 0);");
    CHECK(sraw.kills == sf::kXca);
    auto adde = ClassifySyncedLine("\t__LXER__.ca = (temp.u32 < ctx.r3.u32) | __LXER__.ca;");
    CHECK(adde.kills == 0);
    CHECK((adde.reads & sf::kXca) != 0);
    CHECK((adde.gens & sf::kXca) != 0);
  }
  SECTION("a bare token handed to a hook by reference reads and writes the unit") {
    auto e = ClassifySyncedLine("\tHook(ctx.r3, __LCR6__, __LXER__);");
    CHECK((e.reads & sf::CrField(6)) == sf::CrField(6));
    CHECK((e.gens & sf::kXer) == sf::kXer);
    CHECK(e.kills == 0);
  }
  SECTION("mcrf copies one field into another") {
    auto e = ClassifySyncedLine("\t__LCR2__ = __LCR6__;");
    CHECK(e.kills == sf::CrField(2));
    CHECK(e.reads == sf::CrField(6));
  }
  SECTION("comments are not statements") {
    auto e = ClassifySyncedLine("\t// cmplwi cr6,r11,0");
    CHECK(e.mentioned == 0);
  }
}

TEST_CASE("synced_locals keeps ABI-shaped code free of syncs", "[codegen][synced_locals]") {
  SyncedLocals sl;
  sl.Add(0x82000000, "",
         Fn("sub_82000000",
            {{"\t// cmplwi cr6,r3,0", "\t__LCR6__.compare<uint32_t>(ctx.r3.u32, 0, __LXER__);"},
             {"\t// beq cr6", "\tif (__LCR6__.eq) goto loc_8200000C;"},
             {"\t// bl", "\tctx.lr = 0x8200000C;", "\tsub_82000100(ctx, base);"},
             {"loc_8200000C:", "\t// blr", "\treturn;"}},
            0x82000000));
  sl.Add(0x82000100, "",
         Fn("sub_82000100",
            {{"\t// cmpwi cr6,r4,1", "\t__LCR6__.compare<int32_t>(ctx.r4.s32, 1, __LXER__);"},
             {"\t// bnelr cr6", "\tif (!__LCR6__.eq) return;"},
             {"\t// blr", "\treturn;"}},
            0x82000100));
  sl.Solve();
  std::string caller = sl.Rewrite(0);
  std::string callee = sl.Rewrite(1);
  CHECK(Contains(caller, "\tPPCCRRegister cr6 = ctx.cr6;"));
  CHECK(Contains(caller, "cr6.compare<uint32_t>(ctx.r3.u32, 0, xer);"));
  CHECK_FALSE(Contains(caller, "ctx.cr6 = cr6"));
  CHECK_FALSE(Contains(callee, "ctx.cr6 = cr6"));
  CHECK_FALSE(Contains(caller, "__L"));
  CHECK_FALSE(Contains(caller, "\x1e"));
  // Reloaded after the call (the compiler drops the dead reload).
  CHECK(Contains(caller, "{ sub_82000100(ctx, base); cr6 = ctx.cr6; xer = ctx.xer; }"));
}

TEST_CASE("synced_locals writes back what crosses a call", "[codegen][synced_locals]") {
  SyncedLocals sl;
  // The caller sets cr6 and the callee branches on it before writing it (not
  // ABI, but the recompiled program must still see the value).
  sl.Add(0x82000000, "",
         Fn("sub_82000000",
            {{"loc_82000000:", "\t__LCR6__.compare<uint32_t>(ctx.r3.u32, 0, __LXER__);"},
             {"\tctx.lr = 0x82000008;", "\tsub_82000100(ctx, base);"},
             {"\t// a read after the call", "\tif (__LCR2__.eq) goto loc_82000000;"},
             {"\treturn;"}},
            0x82000000));
  sl.Add(0x82000100, "",
         Fn("sub_82000100",
            {{"\tif (__LCR6__.eq) return;"},
             {"\t__LCR2__.compare<int32_t>(ctx.r4.s32, 0, __LXER__);"},
             {"\treturn;"}},
            0x82000100));
  sl.Solve();
  std::string caller = sl.Rewrite(0);
  std::string callee = sl.Rewrite(1);
  CHECK(Contains(caller, "{ ctx.cr6 = cr6; sub_82000100(ctx, base);"));
  // The callee writes cr2, which its caller reads after the call: written back on return.
  CHECK(Contains(callee, "{ ctx.cr2 = cr2; return; }"));
  // The callee's early return precedes its cr2 write: nothing dirty to store there.
  CHECK(Contains(callee, "if (cr6.eq) return;"));
}

TEST_CASE("synced_locals keeps ctr in ctx for indirect calls", "[codegen][synced_locals]") {
  SyncedLocals sl;
  sl.Add(0x82000000, "",
         Fn("sub_82000000",
            {{"\t__LCTR__.u64 = ctx.r11.u64;"},
             {"\tctx.lr = 0x82000008;", "\tREX_CALL_INDIRECT_FUNC(__LCTR__.u32);"},
             {"\treturn;"}},
            0x82000000));
  sl.Solve();
  std::string fn = sl.Rewrite(0);
  CHECK(Contains(fn, "{ ctx.ctr = ctr; REX_CALL_INDIRECT_FUNC(ctr.u32);"));
}

TEST_CASE("synced_locals sends unmodelled functions back to ctx", "[codegen][synced_locals]") {
  SyncedLocals sl({0x82000100});
  sl.Add(0x82000000, "",
         Fn("sub_82000000",
            {{"\tenv = ctx;", "\t__LCR6__.compare<uint32_t>(ctx.r3.u32, 0, __LXER__);"},
             {"\treturn;"}},
            0x82000000));
  sl.Add(0x82000100, "",
         Fn("sub_82000100", {{"\t__LCR6__.compare<uint32_t>(ctx.r3.u32, 0, __LXER__);"}, {"\treturn;"}},
            0x82000100));
  sl.Solve();
  std::string unmodelled = sl.Rewrite(0);
  std::string excluded = sl.Rewrite(1);
  CHECK(Contains(unmodelled, "ctx.cr6.compare<uint32_t>(ctx.r3.u32, 0, ctx.xer);"));
  CHECK_FALSE(Contains(unmodelled, "PPCCRRegister cr6"));
  CHECK(Contains(excluded, "ctx.cr6.compare<uint32_t>(ctx.r3.u32, 0, ctx.xer);"));
  CHECK(Contains(sl.Report(), "excluded by manifest"));
}

TEST_CASE("synced_locals: a declared setjmp's mfcr reads only what survives longjmp",
          "[codegen][synced_locals]") {
  std::vector<std::string> mfcr = {"\t// mfcr r4"};
  for (int n = 0; n < 8; ++n)
    mfcr.push_back(std::format("\tctx.r4.u64 |= __LCR{}__.lt ? 0x{:X} : 0;", n, 1u << (31 - 4 * n)));
  SyncedLocals sl({}, {{0x82000100, 0x82000200}});
  // The caller dirties cr6 and calls setjmp: no write-back needed when no
  // caller of longjmp reads cr6 after it returns.
  sl.Add(0x82000000, "",
         Fn("sub_82000000",
            {{"\t__LCR6__.compare<uint32_t>(ctx.r3.u32, 0, __LXER__);"},
             {"\tif (__LCR6__.eq) goto loc_82000008;"},
             {"loc_82000008:", "\tctx.lr = 0x8200000C;", "\tsub_82000100(ctx, base);"},
             {"\treturn;"}},
            0x82000000));
  sl.Add(0x82000100, "", Fn("sub_82000100", {mfcr, {"\treturn;"}}, 0x82000100));
  sl.Add(0x82000200, "",
         Fn("sub_82000200", {{"\t__LCR6__.lt = (ctx.r4.u32 & 0x80) != 0;"}, {"\treturn;"}},
            0x82000200));
  sl.Solve();
  CHECK_FALSE(Contains(sl.Rewrite(0), "ctx.cr6 = cr6"));
  CHECK(Contains(sl.Report(), "the mfcr reads (none)"));
}
