/**
 * @file        rexcodegen/synced_locals.cpp
 * @brief       Synchronised register localisation for CR / CTR / XER
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 *
 * See synced_locals.h for the contract. Every rule here is a superset rule:
 * an unrecognised token use counts as both a read and a write, an
 * unrecognised statement shape sends the whole function back to ctx, and a
 * write-back of a field that turns out clean stores the value ctx already
 * holds.
 */

#include "synced_locals.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>

#include <format>

namespace rex::codegen {

namespace sf = synced_field;

namespace {

constexpr std::string_view kTokCr = "__LCR";  // __LCR<n>__
constexpr std::string_view kTokCtr = "__LCTR__";
constexpr std::string_view kTokXer = "__LXER__";
constexpr std::string_view kCtxBase = "(ctx, base";
constexpr std::string_view kIndirect = "REX_CALL_INDIRECT_FUNC(";

bool IsIdent(char c) {
  return std::isalnum(static_cast<unsigned char>(c)) || c == '_';
}

std::string_view StripTabs(std::string_view s) {
  size_t i = 0;
  while (i < s.size() && (s[i] == '\t' || s[i] == ' '))
    ++i;
  return s.substr(i);
}

size_t LeadingTabs(std::string_view s) {
  size_t i = 0;
  while (i < s.size() && s[i] == '\t')
    ++i;
  return i;
}

/// A token occurrence: unit bit(s) and its extent in the line.
struct Tok {
  size_t pos = 0, len = 0;
  uint64_t unit = 0;  // one CR bit, kCtr, or kXer
  int cr = -1;
};

/// Next token at or after `from`, or false.
bool NextTok(std::string_view s, size_t from, Tok& t) {
  for (size_t p = s.find("__L", from); p != std::string_view::npos; p = s.find("__L", p + 1)) {
    std::string_view rest = s.substr(p);
    if (rest.starts_with(kTokCtr)) {
      t = {p, kTokCtr.size(), sf::kCtr, -1};
      return true;
    }
    if (rest.starts_with(kTokXer)) {
      t = {p, kTokXer.size(), sf::kXer, -1};
      return true;
    }
    if (rest.starts_with(kTokCr) && rest.size() >= kTokCr.size() + 3 &&
        rest[kTokCr.size()] >= '0' && rest[kTokCr.size()] <= '7' &&
        rest.substr(kTokCr.size() + 1, 2) == "__") {
      int n = rest[kTokCr.size()] - '0';
      t = {p, kTokCr.size() + 3, sf::CrField(n), n};
      return true;
    }
  }
  return false;
}

/// Bits a member access covers: a CR flag is one bit, anything else the unit.
uint64_t MemberBits(const struct Tok& t, std::string_view member);

uint64_t XerBit(std::string_view member) {
  if (member == "so")
    return sf::kXso;
  if (member == "ov")
    return sf::kXov;
  if (member == "ca")
    return sf::kXca;
  return sf::kXer;
}

uint64_t MemberBits(const Tok& t, std::string_view member) {
  if (t.cr >= 0) {
    if (member == "lt")
      return sf::CrBit(t.cr, 0);
    if (member == "gt")
      return sf::CrBit(t.cr, 1);
    if (member == "eq")
      return sf::CrBit(t.cr, 2);
    if (member == "so" || member == "un")
      return sf::CrBit(t.cr, 3);
    return t.unit;
  }
  if (t.unit == sf::kXer)
    return XerBit(member);
  return t.unit;
}

/// Is the text after a member an assignment / compound assignment / inc-dec?
bool IsWriteAfter(std::string_view after) {
  size_t i = 0;
  while (i < after.size() && after[i] == ' ')
    ++i;
  std::string_view a = after.substr(i);
  if (a.starts_with("++") || a.starts_with("--"))
    return true;
  if (a.starts_with("=") && !a.starts_with("=="))
    return true;
  static constexpr std::string_view ops[] = {"+=", "-=", "|=", "&=", "^=", "*=", "/=",
                                             "%=", "<<=", ">>="};
  for (auto op : ops)
    if (a.starts_with(op))
      return true;
  return false;
}

std::string LocalName(const Tok& t) {
  if (t.unit == sf::kCtr)
    return "ctr";
  if (t.unit == sf::kXer)
    return "xer";
  return std::format("cr{}", t.cr);
}

std::string CtxName(const Tok& t) {
  return "ctx." + LocalName(t);
}

/// Replace every token in `line` with local (or ctx) names.
std::string ReplaceTokens(std::string_view line, bool ctxMode) {
  std::string out;
  out.reserve(line.size());
  size_t from = 0;
  Tok t;
  while (NextTok(line, from, t)) {
    out.append(line.substr(from, t.pos - from));
    out += ctxMode ? CtxName(t) : LocalName(t);
    from = t.pos + t.len;
  }
  out.append(line.substr(from));
  return out;
}

std::string WritebackStmts(uint64_t mask) {
  std::string s;
  for (int n = 0; n < 8; ++n)
    if (mask & sf::CrField(n))
      s += std::format("ctx.cr{0} = cr{0}; ", n);
  if (mask & sf::kCtr)
    s += "ctx.ctr = ctr; ";
  if (mask & sf::kXso)
    s += "ctx.xer.so = xer.so; ";
  if (mask & sf::kXov)
    s += "ctx.xer.ov = xer.ov; ";
  if (mask & sf::kXca)
    s += "ctx.xer.ca = xer.ca; ";
  return s;
}

std::string ReloadStmts(uint64_t mentioned) {
  std::string s;
  for (int n = 0; n < 8; ++n)
    if (mentioned & sf::CrField(n))
      s += std::format("cr{0} = ctx.cr{0}; ", n);
  if (mentioned & sf::kCtr)
    s += "ctr = ctx.ctr; ";
  if (mentioned & sf::kXer)
    s += "xer = ctx.xer; ";
  return s;
}

/// Call statements in a line: [begin, end) of each statement text (end after ';').
struct CallSpan {
  size_t begin = 0, end = 0;
  bool indirect = false;
  std::string name;
};

/// Find the matching ')' for the '(' at `open`; npos if unbalanced.
size_t MatchParen(std::string_view s, size_t open) {
  int depth = 0;
  for (size_t i = open; i < s.size(); ++i) {
    if (s[i] == '(')
      ++depth;
    else if (s[i] == ')') {
      if (--depth == 0)
        return i;
    }
  }
  return std::string_view::npos;
}

/// Returns false if the line uses ctx in a way the analysis does not model.
bool FindCalls(std::string_view s, std::vector<CallSpan>& calls) {
  calls.clear();
  for (size_t p = s.find(kCtxBase); p != std::string_view::npos; p = s.find(kCtxBase, p + 1)) {
    size_t b = p;
    while (b > 0 && IsIdent(s[b - 1]))
      --b;
    if (b == p)
      return false;
    size_t close = MatchParen(s, p);
    if (close == std::string_view::npos || close + 1 >= s.size() || s[close + 1] != ';')
      return false;
    calls.push_back({b, close + 2, false, std::string(s.substr(b, p - b))});
  }
  for (size_t p = s.find(kIndirect); p != std::string_view::npos; p = s.find(kIndirect, p + 1)) {
    size_t open = p + kIndirect.size() - 1;
    size_t close = MatchParen(s, open);
    if (close == std::string_view::npos || close + 1 >= s.size() || s[close + 1] != ';')
      return false;
    calls.push_back({p, close + 2, true, {}});
  }
  // Any other use of the bare context object (ctx = env, env = ctx, helpers taking ctx).
  for (size_t p = s.find("ctx"); p != std::string_view::npos; p = s.find("ctx", p + 1)) {
    if (p > 0 && IsIdent(s[p - 1]))
      continue;
    size_t e = p + 3;
    if (e < s.size() && IsIdent(s[e]))
      continue;
    if (e < s.size() && s[e] == '.')
      continue;
    if (p > 0 && s[p - 1] == '(' && s.substr(p).starts_with("ctx, base"))
      continue;
    return false;
  }
  if (s.find("ppc_setjmp") != std::string_view::npos ||
      s.find("ppc_longjmp") != std::string_view::npos)
    return false;
  std::sort(calls.begin(), calls.end(),
            [](const CallSpan& a, const CallSpan& b) { return a.begin < b.begin; });
  return true;
}

/// lis (`.s64 = <v>;` with the low half zero), addi (`.s64 = X.s64 + <i>;`)
/// and ori (`.u64 = X.u64 | <i>;`) constants of one statement.
void CollectConstants(std::string_view s, std::vector<int64_t>& his, std::vector<int64_t>& los) {
  auto number = [](std::string_view t, int64_t& v) {
    if (t.empty() || !(t.back() == ';'))
      return false;
    t.remove_suffix(1);
    if (t.empty())
      return false;
    size_t i = (t[0] == '-') ? 1 : 0;
    if (i == t.size())
      return false;
    for (size_t k = i; k < t.size(); ++k)
      if (!std::isdigit(static_cast<unsigned char>(t[k])))
        return false;
    v = std::strtoll(std::string(t).c_str(), nullptr, 10);
    return true;
  };
  size_t eq = s.find(".s64 = ");
  if (eq != std::string_view::npos) {
    std::string_view rhs = s.substr(eq + 7);
    int64_t v;
    if (number(rhs, v)) {
      if ((v & 0xFFFF) == 0)
        his.push_back(v);
      return;
    }
    size_t plus = rhs.find(".s64 + ");
    if (plus != std::string_view::npos && number(rhs.substr(plus + 7), v)) {
      los.push_back(v);
      return;
    }
  }
  size_t eqU = s.find(".u64 = ");
  if (eqU != std::string_view::npos) {
    std::string_view rhs = s.substr(eqU + 7);
    size_t bar = rhs.find(".u64 | ");
    int64_t v;
    if (bar != std::string_view::npos && number(rhs.substr(bar + 7), v))
      los.push_back(v);
  }
}

}  // namespace

//=============================================================================
// Line classification
//=============================================================================

SyncedLineEffects ClassifySyncedLine(std::string_view line) {
  SyncedLineEffects e;
  std::string_view s = StripTabs(line);
  if (s.starts_with("//"))
    return e;

  Tok first;
  if (!NextTok(s, 0, first))
    return e;

  // Does `text` read any of `bits` of the unit named by `tokText`?
  auto readsBits = [](std::string_view text, const Tok& like, uint64_t bits) {
    Tok t;
    size_t from = 0;
    while (NextTok(text, from, t)) {
      from = t.pos + t.len;
      if (t.unit != like.unit)
        continue;
      std::string_view after = text.substr(t.pos + t.len);
      if (!after.starts_with("."))
        return true;  // bare use: the whole unit
      size_t m = 1;
      while (m < after.size() && IsIdent(after[m]))
        ++m;
      if (MemberBits(t, after.substr(1, m - 1)) & bits)
        return true;
    }
    return false;
  };

  // Statement-leading full writes of a unit or of single bits.
  bool lineIsCompare = false;
  size_t from = 0;
  if (first.pos == 0) {
    std::string_view after = s.substr(first.len);
    uint64_t killed = 0;
    if (first.cr >= 0 && (after.starts_with(".compare") || after.starts_with(".setFromMask(") ||
                          after.starts_with(".set_raw("))) {
      if (!readsBits(after, first, first.unit)) {
        killed = first.unit;
        lineIsCompare = after.starts_with(".compare");
      }
    } else if (first.cr >= 0 && after.starts_with(" = ")) {
      if (!readsBits(after, first, first.unit))
        killed = first.unit;
    } else if (first.unit == sf::kCtr && after.starts_with(".u64 = ")) {
      if (!readsBits(after, first, first.unit))
        killed = sf::kCtr;
    } else if (after.starts_with(".")) {
      size_t m = 1;
      while (m < after.size() && IsIdent(after[m]))
        ++m;
      std::string_view member = after.substr(1, m - 1);
      std::string_view rest = after.substr(m);
      uint64_t bits = MemberBits(first, member);
      bool singleBit = (first.cr >= 0 && bits != first.unit) ||
                       (first.unit == sf::kXer && bits != sf::kXer);
      if (singleBit && rest.starts_with(" = ") && !readsBits(rest, first, bits))
        killed = bits;
    }
    if (killed) {
      e.kills |= killed;
      e.gens |= killed;
      e.mentioned |= first.unit;
      from = first.len;
    }
  }

  // Every remaining occurrence.
  Tok t;
  while (NextTok(s, from, t)) {
    from = t.pos + t.len;
    e.mentioned |= t.unit;
    bool preIncDec = t.pos >= 2 && (s.substr(t.pos - 2, 2) == "--" || s.substr(t.pos - 2, 2) == "++");
    std::string_view after = s.substr(t.pos + t.len);
    if (!after.starts_with(".")) {
      // Bare token: the integer compare's xer argument reads SO only; the
      // right-hand side of a whole-field copy reads the field; anything else (a
      // by-reference hook argument) reads and writes the whole unit.
      if (t.unit == sf::kXer && lineIsCompare && after.starts_with(")")) {
        e.reads |= sf::kXso;
      } else if (t.cr >= 0 && !preIncDec && after.starts_with(";") && t.pos >= 3 &&
                 s.substr(t.pos - 3, 3) == " = ") {
        e.reads |= t.unit;
      } else {
        e.reads |= t.unit;
        e.gens |= t.unit;
      }
      continue;
    }
    size_t m = 1;
    while (m < after.size() && IsIdent(after[m]))
      ++m;
    std::string_view member = after.substr(1, m - 1);
    std::string_view rest = after.substr(m);
    bool methodCall = rest.starts_with("(");
    bool readOnlyMethod = methodCall && member == "raw";
    uint64_t bits = methodCall ? t.unit : MemberBits(t, member);
    if (preIncDec || IsWriteAfter(rest) || (methodCall && !readOnlyMethod)) {
      e.reads |= bits;
      e.gens |= bits;
    } else {
      e.reads |= bits;
    }
  }
  return e;
}

//=============================================================================
// Parsing
//=============================================================================

size_t SyncedLocals::Add(uint32_t base, std::string name, std::string text) {
  Fn fn;
  fn.base = base;
  fn.text = std::move(text);
  // The emitted name is authoritative: call sites print the same string.
  size_t d = fn.text.find("DEFINE_REX_FUNC(");
  if (d != std::string::npos) {
    size_t b = d + 16, e = fn.text.find(')', b);
    if (e != std::string::npos)
      fn.name = fn.text.substr(b, e - b);
  }
  if (fn.name.empty())
    fn.name = std::move(name);
  size_t index = fns_.size();
  fns_.push_back(std::move(fn));
  Parse(fns_.back());
  byName_.emplace(fns_.back().name, static_cast<int32_t>(index));
  solved_ = false;
  return index;
}

void SyncedLocals::Parse(Fn& fn) {
  std::string_view text = fn.text;
  for (size_t p = 0; p < text.size();) {
    size_t e = text.find('\n', p);
    if (e == std::string_view::npos)
      e = text.size();
    fn.lines.push_back(text.substr(p, e - p));
    p = e + 1;
  }

  auto toCtx = [&fn](std::string reason) {
    if (!fn.ctxMode) {
      fn.ctxMode = true;
      fn.ctxModeReason = std::move(reason);
    }
  };

  uint32_t bodyStart = 0;
  bool haveStart = false, haveEnd = false;
  for (uint32_t i = 0; i < fn.lines.size(); ++i) {
    auto l = fn.lines[i];
    if (l.size() == 2 && l[0] == kSyncedBodyMarker && l[1] == 'B') {
      bodyStart = i;
      haveStart = true;
    } else if (l.size() == 2 && l[0] == kSyncedBodyMarker && l[1] == 'E') {
      fn.bodyEnd = i;
      haveEnd = true;
    }
  }
  if (!haveStart || !haveEnd || fn.bodyEnd < bodyStart) {
    fn.hasMarkers = false;
    return;
  }
  fn.hasMarkers = true;
  fn.headEnd = bodyStart + 1;

  if (exclude_.contains(fn.base))
    toCtx("excluded by manifest");
  if (fn.text.find("SEH_TRY") != std::string::npos)
    toCtx("SEH scope");

  // Instructions.
  for (uint32_t i = fn.headEnd; i < fn.bodyEnd; ++i) {
    auto l = fn.lines[i];
    if (!l.empty() && l[0] == kSyncedInsnMarker) {
      Insn insn;
      insn.addr = static_cast<uint32_t>(std::strtoul(std::string(l.substr(1)).c_str(), nullptr, 16));
      insn.firstLine = i + 1;
      if (!fn.insns.empty())
        fn.insns.back().endLine = i;
      fn.insns.push_back(std::move(insn));
    } else if (fn.insns.empty() && !StripTabs(l).empty()) {
      toCtx("text before the first instruction");
    }
  }
  if (!fn.insns.empty())
    fn.insns.back().endLine = fn.bodyEnd;

  bool isCrSaveFn = false;
  for (const auto& [save, restore] : crSave_)
    if (save == fn.base)
      isCrSaveFn = true;
  std::vector<int64_t> his, los;  // lis values; addi / ori immediates
  std::unordered_map<uint32_t, int32_t> labelToInsn;
  std::vector<std::vector<uint32_t>> gotoTargets(fn.insns.size());
  std::vector<CallSpan> spans;

  for (size_t ii = 0; ii < fn.insns.size(); ++ii) {
    Insn& insn = fn.insns[ii];
    bool controlInside = false;  // goto / return / call / brace inside: kills not honoured
    int32_t lastCallLine = -1;   // most recent call line with nothing but comments after it
    std::string_view lastLine;
    uint32_t lastLineIndex = 0;
    uint64_t killSoFar = 0;
    bool insnIsCrSave = false;
    if (isCrSaveFn) {
      for (uint32_t li = insn.firstLine; li < insn.endLine; ++li) {
        auto t = StripTabs(fn.lines[li]);
        if (t.starts_with("// mfcr ") || t == "// mfcr")
          insnIsCrSave = true;
      }
    }
    for (uint32_t li = insn.firstLine; li < insn.endLine; ++li) {
      auto l = fn.lines[li];
      auto s = StripTabs(l);
      if (s.empty() || s.starts_with("//"))
        continue;
      if (l.starts_with("loc_") && l.ends_with(":")) {
        uint32_t a = static_cast<uint32_t>(std::strtoul(std::string(l.substr(4)).c_str(), nullptr, 16));
        labelToInsn[a] = static_cast<int32_t>(ii);
        continue;
      }

      CollectConstants(s, his, los);

      auto eff = ClassifySyncedLine(l);
      if (insnIsCrSave) {
        // The declared setjmp's mfcr: its CR reads are resolved in Solve().
        eff.reads &= ~sf::kCrAll;
        insn.crSaveRead = true;
      }
      insn.use |= eff.reads & ~killSoFar;
      for (auto& prior : insn.calls)
        prior.useAfter |= eff.reads;  // a statement after a call in this instruction
      killSoFar |= eff.kills;
      insn.gen |= eff.gens;
      fn.mentioned |= eff.mentioned;

      if (s.find('{') != std::string_view::npos || s.find('}') != std::string_view::npos)
        controlInside = true;

      for (size_t g = s.find("goto loc_"); g != std::string_view::npos; g = s.find("goto loc_", g + 1)) {
        uint32_t a = static_cast<uint32_t>(
            std::strtoul(std::string(s.substr(g + 9, 8)).c_str(), nullptr, 16));
        gotoTargets[ii].push_back(a);
        controlInside = true;
      }

      if (!FindCalls(l, spans)) {
        toCtx(std::format("unmodelled context use at {:08X}: {}", insn.addr, std::string(s)));
        spans.clear();
      }
      if (spans.size() > 1)
        toCtx(std::format("two calls on one line at {:08X}", insn.addr));
      bool isReturn = s.find("return;") != std::string_view::npos;
      if (!spans.empty()) {
        controlInside = true;
        Call c;
        c.line = li;
        if (spans[0].indirect) {
          c.kind = Call::kIndirect;
        } else {
          c.kind = Call::kDirect;  // resolved by name in Solve()
        }
        insn.calls.push_back(c);
        if (isReturn)
          toCtx(std::format("call and return on one line at {:08X}", insn.addr));
        lastCallLine = static_cast<int32_t>(li);
      } else if (isReturn) {
        controlInside = true;
        if (lastCallLine >= 0 && s == "return;") {
          insn.calls.back().tail = true;  // the return right after a tail call
        } else {
          insn.hasExit = true;
        }
        lastCallLine = -1;
      } else {
        lastCallLine = -1;
      }
      lastLine = l;
      lastLineIndex = li;
    }

    insn.kill = controlInside ? 0 : killSoFar;
    if (controlInside)
      insn.use |= 0;  // reads already counted before any kill

    if (!lastLine.empty()) {
      std::string_view s = StripTabs(lastLine);
      size_t tabs = LeadingTabs(lastLine);
      if (tabs == 1 && (s == "return;" || s.starts_with("goto loc_")))
        insn.fallthrough = false;
      // A top-level call as the last statement: everything is synced after it.
      if (tabs == 1 && !insn.calls.empty() && insn.calls.back().line == lastLineIndex &&
          !insn.calls.back().tail) {
        bool braces = false;
        for (uint32_t li = insn.firstLine; li < insn.endLine; ++li) {
          auto t = StripTabs(fn.lines[li]);
          if (t.starts_with("//"))
            continue;
          if (t.find('{') != std::string_view::npos || t.find('}') != std::string_view::npos ||
              t.find("goto ") != std::string_view::npos ||
              t.find("return;") != std::string_view::npos)
            braces = true;
        }
        if (!braces && insn.calls.size() == 1)
          insn.clearsDirty = true;
      }
    }
  }

  // Every address this function can form from a lis and an addi / ori
  // (flow-insensitive, so a superset of the real ones).
  std::sort(his.begin(), his.end());
  his.erase(std::unique(his.begin(), his.end()), his.end());
  std::sort(los.begin(), los.end());
  los.erase(std::unique(los.begin(), los.end()), los.end());
  for (int64_t h : his) {
    fn.formedAddrs.push_back(static_cast<uint32_t>(h));
    for (int64_t lo : los) {
      fn.formedAddrs.push_back(static_cast<uint32_t>(h + lo));
      fn.formedAddrs.push_back(static_cast<uint32_t>(h) | static_cast<uint32_t>(lo));
    }
  }

  for (size_t ii = 0; ii < fn.insns.size(); ++ii) {
    for (uint32_t a : gotoTargets[ii]) {
      auto it = labelToInsn.find(a);
      if (it == labelToInsn.end()) {
        toCtx(std::format("goto to unknown label {:08X}", a));
        continue;
      }
      fn.insns[ii].succ.push_back(it->second);
    }
  }
}

//=============================================================================
// Dataflow
//=============================================================================

uint64_t SyncedLocals::CallUse(const Call& c) const {
  if (c.kind == Call::kDirect && c.callee >= 0)
    return fns_[c.callee].entryLive;
  if (c.kind == Call::kIndirect)
    return indirectEntryLive_;
  // Imports, rexcrt replacements and ppc_trap are host code. No host code reads
  // cr / ctr / xer from a PPCContext before writing it (audited: the SDK's only
  // reader is XThread::Save, which refuses running threads); whatever host code
  // writes lands in ctx at once and is reloaded after the call.
  return 0;
}

void SyncedLocals::Liveness(Fn& fn, std::vector<uint64_t>& liveIn,
                            std::vector<uint64_t>& liveOut) const {
  const size_t n = fn.insns.size();
  liveIn.assign(n, 0);
  liveOut.assign(n, 0);
  const uint64_t rl = ReturnLiveOf(fn);
  bool changed = true;
  while (changed) {
    changed = false;
    for (size_t k = n; k-- > 0;) {
      const Insn& insn = fn.insns[k];
      uint64_t out = 0;
      if (insn.fallthrough)
        out |= (k + 1 < n) ? liveIn[k + 1] : rl;  // falling off the end returns
      for (int32_t s : insn.succ)
        out |= liveIn[s];
      uint64_t in = insn.use | (out & ~insn.kill);
      if (insn.crSaveRead)
        in |= CrSaveUse(fn);
      if (insn.hasExit)
        in |= rl;
      for (const Call& c : insn.calls)
        in |= CallUse(c) | (c.tail ? rl : static_cast<uint64_t>(out | c.useAfter));
      if (out != liveOut[k] || in != liveIn[k]) {
        liveOut[k] = out;
        liveIn[k] = in;
        changed = true;
      }
    }
  }
}

void SyncedLocals::Dirty(const Fn& fn, std::vector<uint64_t>& dirtyIn) const {
  const size_t n = fn.insns.size();
  dirtyIn.assign(n, 0);
  bool changed = true;
  while (changed) {
    changed = false;
    for (size_t k = 0; k < n; ++k) {
      const Insn& insn = fn.insns[k];
      uint64_t out = insn.clearsDirty ? 0 : static_cast<uint64_t>(dirtyIn[k] | insn.gen);
      auto flow = [&](size_t s) {
        uint64_t v = dirtyIn[s] | out;
        if (v != dirtyIn[s]) {
          dirtyIn[s] = v;
          changed = true;
        }
      };
      if (insn.fallthrough && k + 1 < n)
        flow(k + 1);
      for (int32_t s : insn.succ)
        flow(static_cast<size_t>(s));
    }
  }
}

void SyncedLocals::Solve() {
  // Resolve direct callees by emitted name.
  for (auto& fn : fns_) {
    for (auto& insn : fn.insns) {
      for (auto& c : insn.calls) {
        if (c.kind != Call::kDirect)
          continue;
        std::string_view l = fn.lines[c.line];
        size_t p = l.find(kCtxBase);
        size_t b = p;
        while (b > 0 && IsIdent(l[b - 1]))
          --b;
        auto it = byName_.find(std::string(l.substr(b, p - b)));
        if (it == byName_.end()) {
          c.kind = Call::kUnknown;  // import, host helper (ppc_trap), or not emitted here
        } else {
          c.callee = it->second;
        }
      }
    }
  }

  // Unclassifiable functions: fields stay in ctx and the summary is the most
  // conservative one (reads everything on entry, everything it calls must
  // write back everything on return).
  auto conservative = [](const Fn& fn) {
    return fn.ctxMode && fn.ctxModeReason != "excluded by manifest";
  };
  for (auto& fn : fns_) {
    if (!fn.hasMarkers)
      continue;
    if (conservative(fn)) {
      fn.entryLive = sf::kAll;
      for (auto& insn : fn.insns)
        for (auto& c : insn.calls) {
          if (c.kind == Call::kDirect)
            fns_[c.callee].returnLive = sf::kAll;
          else if (c.kind == Call::kIndirect)
            indirectReturnLive_ = sf::kAll;
        }
    }
  }

  for (const auto& [save, restore] : crSave_) {
    int32_t si = -1, ri = -1;
    for (size_t i = 0; i < fns_.size(); ++i) {
      if (fns_[i].base == save)
        si = static_cast<int32_t>(i);
      if (fns_[i].base == restore)
        ri = static_cast<int32_t>(i);
    }
    if (si >= 0 && ri >= 0) {
      fns_[si].crRestore = ri;
    } else if (si >= 0) {
      // Without its restore the save reads everything (the plain rule).
      for (auto& insn : fns_[si].insns)
        if (insn.crSaveRead)
          insn.use |= sf::kCrAll;
    }
  }

  // Possible indirect targets: an image word or an address formed in code.
  {
    std::unordered_map<uint32_t, int32_t> byBase;
    for (size_t i = 0; i < fns_.size(); ++i)
      byBase.emplace(fns_[i].base, static_cast<int32_t>(i));
    for (uint32_t w : imageWords_) {
      auto it = byBase.find(w);
      if (it != byBase.end()) {
        fns_[it->second].addrTaken = true;
        fns_[it->second].addrTakenBy = 1;
      }
    }
    for (const auto& fn : fns_)
      for (uint32_t a : fn.formedAddrs) {
        auto it = byBase.find(a);
        if (it != byBase.end() && !fns_[it->second].addrTaken) {
          fns_[it->second].addrTaken = true;
          fns_[it->second].addrTakenBy = fn.base;
        }
      }
  }

  // The host's indirect entries (census hooks) read ctr: keep ctx.ctr equal to the target.
  indirectEntryLive_ = sf::kCtr;
  std::vector<uint64_t> liveIn, liveOut;
  rounds_ = 0;
  bool changed = true;
  while (changed) {
    changed = false;
    ++rounds_;
    for (auto& fn : fns_) {
      if (!fn.hasMarkers || conservative(fn) || fn.insns.empty())
        continue;
      Liveness(fn, liveIn, liveOut);
      const uint64_t rl = ReturnLiveOf(fn);
      if ((fn.entryLive | liveIn[0]) != fn.entryLive) {
        fn.entryLive |= liveIn[0];
        changed = true;
      }
      for (size_t k = 0; k < fn.insns.size(); ++k) {
        const Insn& insn = fn.insns[k];
        for (const Call& c : insn.calls) {
          uint64_t la = c.tail ? rl : static_cast<uint64_t>(liveOut[k] | c.useAfter);
          if (c.kind == Call::kDirect) {
            auto& callee = fns_[c.callee];
            if ((callee.returnLive | la) != callee.returnLive) {
              callee.returnLive |= la;
              changed = true;
            }
          } else if (c.kind == Call::kIndirect) {
            if ((indirectReturnLive_ | la) != indirectReturnLive_) {
              indirectReturnLive_ |= la;
              changed = true;
            }
          }
        }
      }
    }
    uint64_t ie = sf::kCtr;
    for (const auto& fn : fns_)
      if (fn.addrTaken)
        ie |= fn.entryLive;
    if (ie != indirectEntryLive_) {
      indirectEntryLive_ |= ie;
      changed = true;
    }
  }

  for (auto& fn : fns_) {
    if (!fn.hasMarkers || fn.ctxMode || fn.insns.empty())
      continue;
    Liveness(fn, liveIn, fn.liveOut);
    Dirty(fn, fn.dirtyIn);
  }
  solved_ = true;
}

//=============================================================================
// Rewrite
//=============================================================================

std::string SyncedLocals::Rewrite(size_t index) const {
  const Fn& fn = fns_[index];
  std::string out;
  out.reserve(fn.text.size() + fn.text.size() / 8);

  auto emitLine = [&out](std::string_view l) {
    out.append(l);
    out += '\n';
  };

  if (!fn.hasMarkers) {
    for (auto l : fn.lines)
      if (!(l.size() == 2 && l[0] == kSyncedBodyMarker) && !(!l.empty() && l[0] == kSyncedInsnMarker))
        emitLine(ReplaceTokens(l, true));
    if (!out.empty() && fn.text.back() != '\n')
      out.pop_back();
    return out;
  }

  const bool ctxMode = fn.ctxMode || !solved_;
  if (ctxMode) {
    for (auto l : fn.lines)
      if (!(l.size() == 2 && l[0] == kSyncedBodyMarker) && !(!l.empty() && l[0] == kSyncedInsnMarker))
        emitLine(ReplaceTokens(l, true));
    if (!out.empty() && fn.text.back() != '\n')
      out.pop_back();
    return out;
  }
  for (uint32_t i = 0; i + 1 < fn.headEnd; ++i)
    emitLine(fn.lines[i]);

  if (!ctxMode) {
    for (int n = 0; n < 8; ++n)
      if (fn.mentioned & sf::CrField(n))
        out += std::format("\tPPCCRRegister cr{0} = ctx.cr{0};\n", n);
    if (fn.mentioned & sf::kCtr)
      out += "\tPPCRegister ctr = ctx.ctr;\n";
    if (fn.mentioned & sf::kXer)
      out += "\tPPCXERRegister xer = ctx.xer;\n";
  }

  const uint64_t rl = ReturnLiveOf(fn);
  const std::string reload = ReloadStmts(fn.mentioned);
  std::vector<CallSpan> spans;

  for (size_t k = 0; k < fn.insns.size(); ++k) {
    const Insn& insn = fn.insns[k];
    uint64_t dirty = ctxMode ? 0 : static_cast<uint64_t>((fn.dirtyIn[k] | insn.gen) & fn.mentioned);
    size_t callIdx = 0;
    for (uint32_t li = insn.firstLine; li < insn.endLine; ++li) {
      std::string l = ReplaceTokens(fn.lines[li], ctxMode);
      if (ctxMode) {
        emitLine(l);
        continue;
      }
      std::string_view raw = fn.lines[li];
      if (callIdx < insn.calls.size() && insn.calls[callIdx].line == li) {
        const Call& c = insn.calls[callIdx++];
        uint64_t la = c.tail ? rl : static_cast<uint64_t>(fn.liveOut[k] | c.useAfter);
        uint64_t wb = dirty & (CallUse(c) | la);
        std::string pre = WritebackStmts(wb);
        std::string post = c.tail ? std::string() : reload;
        if (!pre.empty() || !post.empty()) {
          if (FindCalls(l, spans) && spans.size() == 1) {
            const auto& sp = spans[0];
            std::string stmt = l.substr(sp.begin, sp.end - sp.begin);
            l = l.substr(0, sp.begin) + "{ " + pre + stmt + " " + post + "}" + l.substr(sp.end);
          }
        }
        emitLine(l);
        continue;
      }
      auto s = StripTabs(raw);
      if (!s.starts_with("//") && s.find("return;") != std::string_view::npos) {
        // A tail call's return was marked on the call; every other return is an exit.
        bool tailReturn = false;
        for (const Call& c : insn.calls)
          if (c.tail && c.line < li) {
            // the return line directly following that call (comments aside)
            uint32_t nxt = c.line + 1;
            while (nxt < insn.endLine && StripTabs(fn.lines[nxt]).starts_with("//"))
              ++nxt;
            if (nxt == li)
              tailReturn = true;
          }
        uint64_t wb = tailReturn ? 0 : static_cast<uint64_t>(dirty & rl);
        if (wb) {
          std::string pre = WritebackStmts(wb);
          std::string r;
          size_t from = 0;
          for (size_t p = l.find("return;"); p != std::string::npos; p = l.find("return;", from)) {
            r += l.substr(from, p - from);
            r += "{ " + pre + "return; }";
            from = p + 7;
          }
          r += l.substr(from);
          l = std::move(r);
        }
      }
      emitLine(l);
    }
  }

  // Falling off the end of the body is a return.
  if (!ctxMode && !fn.insns.empty() && fn.insns.back().fallthrough) {
    const Insn& last = fn.insns.back();
    uint64_t d = last.clearsDirty ? 0 : static_cast<uint64_t>((fn.dirtyIn.back() | last.gen) & fn.mentioned);
    std::string wb = WritebackStmts(d & rl);
    if (!wb.empty())
      out += "\t" + wb + "\n";
  }

  for (uint32_t i = fn.bodyEnd + 1; i < fn.lines.size(); ++i)
    emitLine(fn.lines[i]);
  // Preserve the original trailing-newline shape.
  if (!out.empty() && !fn.text.empty() && fn.text.back() != '\n')
    out.pop_back();
  return out;
}

//=============================================================================
// Report
//=============================================================================

std::string SyncedLocals::Report() const {
  auto unit = [](int b) -> uint64_t {
    if (b < 8)
      return sf::CrField(b);
    static constexpr uint64_t rest[4] = {sf::kCtr, sf::kXso, sf::kXov, sf::kXca};
    return rest[b - 8];
  };
  static const char* names[12] = {"cr0", "cr1", "cr2", "cr3", "cr4", "cr5",
                                  "cr6", "cr7", "ctr", "xer.so", "xer.ov", "xer.ca"};
  size_t total = 0, synced = 0, ctxCount = 0, stubs = 0;
  size_t entryHas[12] = {}, returnHas[12] = {}, wbCall[12] = {}, wbExit[12] = {};
  size_t calls = 0, indirect = 0, unknown = 0;
  std::string ctxList, entryList;
  for (const auto& fn : fns_) {
    ++total;
    if (!fn.hasMarkers) {
      ++stubs;
      continue;
    }
    if (fn.ctxMode) {
      ++ctxCount;
      if (ctxList.size() < 20000)
        ctxList += std::format("  {:08X} {}: {}\n", fn.base, fn.name, fn.ctxModeReason);
    } else {
      ++synced;
    }
    for (int b = 0; b < 12; ++b) {
      if (fn.entryLive & unit(b))
        ++entryHas[b];
      if (fn.returnLive & unit(b))
        ++returnHas[b];
    }
    if (!fn.ctxMode && (fn.entryLive & (sf::kCrAll | sf::kCtr | sf::kXca | sf::kXov)) &&
        entryList.size() < 20000) {
      std::string f;
      for (int b = 0; b < 12; ++b)
        if (fn.entryLive & unit(b) & ~sf::kXso)
          f += std::string(" ") + names[b];
      entryList += std::format("  {:08X} {}:{}\n", fn.base, fn.name, f);
    }
    if (fn.ctxMode || fn.insns.empty())
      continue;
    const uint64_t rl = ReturnLiveOf(fn);
    for (size_t k = 0; k < fn.insns.size(); ++k) {
      const Insn& insn = fn.insns[k];
      uint64_t dirty = (fn.dirtyIn[k] | insn.gen) & fn.mentioned;
      for (const Call& c : insn.calls) {
        ++calls;
        indirect += c.kind == Call::kIndirect;
        unknown += c.kind == Call::kUnknown;
        uint64_t la = c.tail ? rl : static_cast<uint64_t>(fn.liveOut[k] | c.useAfter);
        uint64_t wb = dirty & (CallUse(c) | la);
        for (int b = 0; b < 12; ++b)
          wbCall[b] += (wb & unit(b)) != 0;
      }
      if (insn.hasExit) {
        uint64_t wb = dirty & rl;
        for (int b = 0; b < 12; ++b)
          wbExit[b] += (wb & unit(b)) != 0;
      }
    }
  }
  std::string r;
  r += std::format("synced_locals: {} functions ({} synced, {} kept in ctx, {} stubs), {} fixpoint rounds\n",
                   total, synced, ctxCount, stubs, rounds_);
  r += std::format("call sites in synced functions: {} ({} indirect, {} import/unknown)\n", calls,
                   indirect, unknown);
  size_t taken = 0;
  for (const auto& fn : fns_)
    taken += fn.addrTaken;
  r += std::format("address-taken functions (possible indirect targets): {}\n", taken);
  auto mask = [&unit](uint64_t m) {
    std::string s;
    for (int b = 0; b < 12; ++b)
      if (m & unit(b))
        s += std::string(" ") + names[b];
    return s.empty() ? std::string(" (none)") : s;
  };
  r += "indirect-call entry live:" + mask(indirectEntryLive_) + "\n";
  r += "indirect-call return live:" + mask(indirectReturnLive_) + "\n";
  r += "field    entry-live-fns return-live-fns writebacks@call writebacks@return\n";
  for (int b = 0; b < 12; ++b)
    r += std::format("{:8} {:14} {:15} {:15} {:17}\n", names[b], entryHas[b], returnHas[b], wbCall[b],
                     wbExit[b]);
  // Functions whose own instructions read a field the caller set (calls and
  // returns not counted): the sources every EntryLive above derives from.
  {
    std::string roots;
    size_t rootCount = 0;
    for (const auto& fn : fns_) {
      if (!fn.hasMarkers || fn.insns.empty())
        continue;
      const size_t n = fn.insns.size();
      std::vector<uint64_t> in(n, 0);
      bool ch = true;
      while (ch) {
        ch = false;
        for (size_t k = n; k-- > 0;) {
          const Insn& insn = fn.insns[k];
          uint64_t o = 0;
          if (insn.fallthrough && k + 1 < n)
            o |= in[k + 1];
          for (int32_t s2 : insn.succ)
            o |= in[s2];
          uint64_t v = insn.use | (o & ~insn.kill) | (insn.crSaveRead ? CrSaveUse(fn) : 0);
          if (v != in[k]) {
            in[k] = v;
            ch = true;
          }
        }
      }
      uint64_t own = in[0] & ~sf::kXso;
      if (own) {
        ++rootCount;
        if (roots.size() < 20000)
          roots += std::format("  {:08X} {}:{} (address taken: {})\n", fn.base, fn.name, mask(own),
                               !fn.addrTaken ? std::string("no")
                               : fn.addrTakenBy == 1 ? std::string("image word")
                                                     : std::format("formed in {:08X}", fn.addrTakenBy));
      }
    }
    r += std::format("functions whose own code reads a caller-set field ({}):\n", rootCount) + roots;
    for (const auto& fn : fns_)
      if (fn.crRestore >= 0)
        r += std::format("declared CR save {:08X} -> restore {:08X}: the mfcr reads{}\n", fn.base,
                         fns_[fn.crRestore].base, mask(CrSaveUse(fn)));
  }
  r += "functions kept in ctx:\n" + ctxList;
  r += "synced functions reading cr/ctr/xer.ca/xer.ov on entry (value from the caller):\n" + entryList;
  return r;
}

}  // namespace rex::codegen
