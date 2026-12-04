/**
 * @file        codegen/synced_locals.h
 * @brief       Synchronised register localisation for CR / CTR / XER
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 *
 * The *_as_local flags turn a context field into a zero-initialised C++ local
 * that is never seeded from nor written back to the PPCContext. That is only
 * sound when no value of the field crosses a function boundary, which nothing
 * checks. `synced_locals` keeps cr0-cr7, ctr and the three XER bits in locals
 * while preserving the context exactly where it can be observed:
 *
 *   - every local is seeded from ctx at function entry and reloaded from ctx
 *     after every call (the C++ compiler drops the dead ones);
 *   - before a call, a field that may have been written since the last sync
 *     is stored back when the callee may read it before writing it
 *     (EntryLive) or the caller may read it after the call (LiveAfter);
 *   - before a return, a possibly-written field is stored back when a caller
 *     may read it after the call returns (ReturnLive).
 *
 * EntryLive / ReturnLive are computed over the whole image by a monotone
 * fixpoint. An indirect call may reach any function whose address is taken
 * (an image word, or formed by lis + addi/ori in code). Imports, rexcrt
 * replacements and ppc_trap are host code, which never reads these fields
 * before writing them (anything it writes is in ctx and reloaded after the
 * call); host entries reached indirectly may read ctr, so it is always
 * written back before an indirect call. A function whose text
 * the analysis cannot classify is emitted with the fields in ctx (the old
 * codegen) and given the most conservative summary.
 *
 * The emitter runs in a token mode (cr(i) -> __LCRi__, ctr() -> __LCTR__,
 * xer() -> __LXER__) with one marker line per guest instruction; this module
 * classifies the token occurrences, solves the dataflow and rewrites the
 * tokens into locals plus the sync statements.
 */

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rex::codegen {

/// Marker lines the emitter writes in synced mode (each followed by '\n').
inline constexpr char kSyncedInsnMarker = '\x1e';  ///< "\x1e<hex address>"
inline constexpr char kSyncedBodyMarker = '\x1d';  ///< "\x1d" "B" (body start) / "E" (body end)

/// Field bits. CR is tracked per bit (field n, bit b at 4n+b; b = lt, gt, eq,
/// so) so that partial writes such as stwcx.'s lt/gt/eq are exact kills; ctr
/// is one unit; XER is split by bit. Write-back and reload are per CR field.
namespace synced_field {
inline constexpr uint64_t kCtr = 1ull << 32;
inline constexpr uint64_t kXso = 1ull << 33;
inline constexpr uint64_t kXov = 1ull << 34;
inline constexpr uint64_t kXca = 1ull << 35;
inline constexpr uint64_t kXer = kXso | kXov | kXca;
inline constexpr uint64_t kCrAll = 0xFFFFFFFFull;
inline constexpr uint64_t kAll = (1ull << 36) - 1;
constexpr uint64_t CrField(int n) {
  return 0xFull << (4 * n);
}
constexpr uint64_t CrBit(int n, int b) {
  return 1ull << (4 * n + b);
}
}  // namespace synced_field

/// Effects of one emitted line (exposed for tests).
struct SyncedLineEffects {
  uint64_t reads = 0;  ///< bits read (rw counted here too)
  uint64_t kills = 0;  ///< bits fully written without being read first
  uint64_t gens = 0;   ///< bits possibly written
  uint64_t mentioned = 0;  ///< whole units (CR fields, ctr, xer) named
};

/// Classify the token occurrences of one emitted line.
SyncedLineEffects ClassifySyncedLine(std::string_view line);

class SyncedLocals {
 public:
  explicit SyncedLocals(std::unordered_set<uint32_t> exclude = {},
                        std::vector<std::pair<uint32_t, uint32_t>> crSave = {})
      : exclude_(std::move(exclude)), crSave_(std::move(crSave)) {}

  /// Register a function's tokenized emitCpp() output. Returns its index.
  size_t Add(uint32_t base, std::string name, std::string text);

  /// 32-bit words found in the image's sections: a function whose address is
  /// one of them (or is formed by lis + addi/ori in some function) may be the
  /// target of an indirect call.
  void SetImageWords(std::unordered_set<uint32_t> words) { imageWords_ = std::move(words); }

  /// Solve EntryLive / ReturnLive over every added function.
  void Solve();

  /// Final C++ for function `index` (tokens replaced, sync inserted, markers removed).
  std::string Rewrite(size_t index) const;

  /// Human-readable summary of the analysis.
  std::string Report() const;

 private:
  struct Call {
    enum Kind : uint8_t { kDirect, kIndirect, kUnknown };
    Kind kind = kUnknown;
    int32_t callee = -1;  ///< function index for kDirect when known
    bool tail = false;
    uint32_t line = 0;  ///< line index within the function
    uint64_t useAfter = 0;  ///< bits read by later statements of the same instruction
  };
  struct Insn {
    uint32_t addr = 0;
    uint32_t firstLine = 0, endLine = 0;  ///< [firstLine, endLine) in Fn::lines
    uint64_t use = 0, kill = 0, gen = 0;
    bool fallthrough = true;
    bool hasExit = false;
    bool clearsDirty = false;
    bool crSaveRead = false;  ///< a declared setjmp's mfcr: CR use deferred to Solve()
    std::vector<int32_t> succ;
    std::vector<Call> calls;
  };
  struct Fn {
    uint32_t base = 0;
    std::string name;
    std::string text;
    std::vector<std::string_view> lines;  ///< views into text
    uint32_t headEnd = 0;   ///< first line after the body-start marker
    uint32_t bodyEnd = 0;   ///< index of the body-end marker line
    std::vector<Insn> insns;
    uint64_t mentioned = 0;
    bool addrTaken = false;
    uint32_t addrTakenBy = 0;  ///< 1 = image word, else the base of a function forming it
    std::vector<uint32_t> formedAddrs;  ///< lis + addi/ori constants formed in this function
    bool ctxMode = false;   ///< fields stay in ctx (unclassifiable / excluded / SEH)
    std::string ctxModeReason;
    bool hasMarkers = false;
    uint64_t entryLive = 0, returnLive = 0;
    int32_t crRestore = -1;  ///< for a declared save function: the restore function's index
    // filled by Solve()
    std::vector<uint64_t> liveOut, dirtyIn;
  };

  void Parse(Fn& fn);
  void Liveness(Fn& fn, std::vector<uint64_t>& liveIn, std::vector<uint64_t>& liveOut) const;
  void Dirty(const Fn& fn, std::vector<uint64_t>& dirtyIn) const;
  uint64_t CallUse(const Call& c) const;
  uint64_t ReturnLiveOf(const Fn& fn) const {
    return fn.returnLive | (fn.addrTaken ? indirectReturnLive_ : 0);
  }

  uint64_t CrSaveUse(const Fn& fn) const {
    return fn.crRestore >= 0 ? (ReturnLiveOf(fns_[fn.crRestore]) & synced_field::kCrAll) : 0;
  }

  std::unordered_set<uint32_t> exclude_;
  std::vector<std::pair<uint32_t, uint32_t>> crSave_;
  std::vector<Fn> fns_;
  std::unordered_map<std::string, int32_t> byName_;
  std::unordered_set<uint32_t> imageWords_;
  uint64_t indirectEntryLive_ = 0;
  uint64_t indirectReturnLive_ = 0;
  uint32_t rounds_ = 0;
  bool solved_ = false;
};

}  // namespace rex::codegen
