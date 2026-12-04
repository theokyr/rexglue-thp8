/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <bit>
#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstring>
#include <string_view>

#include <format>

#include <rex/bit.h>
#include <rex/platform/perf.h>
#include <rex/logging/log_category.h>
#include <rex/chrono.h>
#include "gpu/xenos/command_processor.h"
#include "gpu/xenos/cp_phase_timers.h"
#include "gpu/xenos/native_telemetry.h"
#include "gpu/xenos/xenos_settings.h"
#include "gpu/xenos/xenos_graphics_driver_base.h"
#include "gpu/xenos/physical_memory.h"
#include <rex/xenos/texture.h>
#include "gpu/xenos/sampler_info.h"
#include <rex/xenos/fetch.h>
#include <rex/xenos/format.h>
#include <rex/xenos/packet.h>
#include <rex/xenos/state.h>
#include <rex/assert.h>
#include <rex/math.h>
#include <rex/memory.h>
#include <rex/memory/stream.h>
#include <rex/utility.h>
#include <rex/platform/sync.h>

namespace rex::gpu {

using namespace rex::xenos;

namespace {

ReadbackResolveMode ParseReadbackResolveMode(std::string_view value) {
  if (value == "fast") {
    return ReadbackResolveMode::kFast;
  }
  if (value == "some") {
    return ReadbackResolveMode::kSome;
  }
  if (value == "full") {
    return ReadbackResolveMode::kFull;
  }
  return ReadbackResolveMode::kDisabled;
}

log::OncePerKey<1> store_failed_once;

void StoreReleaseHost(IPhysicalMemory& memory, u32 address, u32 value) {
  const u32 physical = address & kPhysicalAddressMask;
  if (auto stored = memory.StoreRelease32(physical, value); !stored) {
    REXGPU_WARN_ONCE(store_failed_once, 0, "GPU: Store to physical {:08X} failed, {}", physical,
                     stored.error().message);
  }
}

void StoreRelease(IPhysicalMemory& memory, u32 address, u32 value) {
  StoreReleaseHost(memory, address, rex::byte_swap(value));
}

u32 LoadAcquire(IPhysicalMemory& memory, u32 address) {
  auto value = memory.LoadAcquire32(address & kPhysicalAddressMask);
  return value ? rex::byte_swap(*value) : 0;
}

// THP8 (a4fe91a1): host tick at which the last draw packet of the frame finished, or 0 when
// nothing was drawn since the previous swap. Command processor thread only, and only while
// gpu.xenos.native_stats is on. The delta from here to the end of swap handling is the command
// processor drain the guest's swap-complete callback waits on.
u64 g_last_draw_tick = 0;

// THP8 (a4fe91a1): command processor parse fastpath. Every switch is latched once per primary
// buffer batch and is false until gpu.xenos.cp_fastpath is set, so the default loop is the stock
// one. File scope because the parse loop belongs to the single command processor and runs only on
// its thread; the guest MMIO path writes the register file directly and never reaches
// CommandProcessor::WriteRegister.
bool g_cp_fastpath_reg_info = false;
bool g_cp_fastpath_bulk_regs = false;
bool g_cp_fastpath_type0_constant_ranges = false;
bool g_cp_fastpath_stats = false;
// THP8 (380bead8): gpu.xenos.cp_phase_timers, latched per primary buffer batch.
bool g_cp_phase_timers_enabled = false;

// THP8 (25100a59, 8e997033): pipeline drain frequency census (gpu.xenos.cp_drain_census, latched
// per primary buffer batch). A two stage command processor overlaps parse with issue, but any
// packet that observes GPU progress, loads a shader or swaps must drain it first, so drain
// frequency and the runs of draws between drains bound the achievable overlap. Read only;
// reported and reset once per swap.
bool g_cp_drain_census = false;

struct DrainCensus {
  u64 drains = 0;
  u64 draws = 0;
  u64 run = 0;
  u64 run_min = ~u64{0};
  u64 run_max = 0;
  u64 runs_counted = 0;
  u64 runs_len_sum = 0;
};
DrainCensus g_drain_census;

// IM_LOAD is a drain reason because it is no register write: it loads the active shaders the
// issue stage reads and mutates the shader cache it touches, which a register delta cannot carry.
enum DrainReason : u32 {
  kDrainObserve = 0,  // VIZ_QUERY, EVENT_WRITE*, MEM_WRITE, REG_TO_MEM, COND_WRITE, INTERRUPT
  kDrainShader,       // IM_LOAD, IM_LOAD_IMMEDIATE
  kDrainSwap,
  kDrainReasonCount,
};
u64 g_drain_reasons[kDrainReasonCount] = {};

void DrainCensusNoteDraw() {
  if (!g_cp_drain_census) {
    return;
  }
  ++g_drain_census.draws;
  ++g_drain_census.run;
}

void DrainCensusNoteDrain(DrainReason reason = kDrainObserve) {
  if (!g_cp_drain_census) {
    return;
  }
  ++g_drain_reasons[reason];
  ++g_drain_census.drains;
  // A drain with no draws since the last is a zero length run and is counted: back to back
  // drains are what would sink the design.
  g_drain_census.run_min = std::min(g_drain_census.run_min, g_drain_census.run);
  g_drain_census.run_max = std::max(g_drain_census.run_max, g_drain_census.run);
  g_drain_census.runs_len_sum += g_drain_census.run;
  ++g_drain_census.runs_counted;
  g_drain_census.run = 0;
}

void DrainCensusReport() {
  if (!g_cp_drain_census) {
    return;
  }
  const DrainCensus& c = g_drain_census;
  const double mean_run = c.runs_counted ? double(c.runs_len_sum) / double(c.runs_counted) : 0.0;
  REXGPU_INFO(
      "cp-drain-census: draws={} drains={} runs={} mean_run={:.2f} min_run={} max_run={} "
      "observe={} shader={} swap={}",
      c.draws, c.drains, c.runs_counted, mean_run, c.run_min == ~u64{0} ? 0 : c.run_min,
      c.run_max, g_drain_reasons[kDrainObserve], g_drain_reasons[kDrainShader],
      g_drain_reasons[kDrainSwap]);
  g_drain_census = DrainCensus{};
  for (u64& reason : g_drain_reasons) {
    reason = 0;
  }
}

// Register classes built once from the register table.
//  known: RegisterFile::GetRegisterInfo(index) != nullptr, answering the unknown register log
//         without the large switch.
//  plain: known and special-cased by no WriteRegister implementation, so storing the value is the
//         whole effect. The excluded sets are the branches of CommandProcessor::WriteRegister
//         (scratch writeback, COHER_STATUS_HOST, the gamma ramp state machine) and of the Vulkan
//         and D3D12 overrides (shader constants, bool/loop constants, fetch constants). A future
//         special case must be excluded here too. Over-marking non-plain is always safe.
constexpr u32 kRegisterBitWords = (RegisterFile::kRegisterCount + 63) / 64;

struct RegisterClassBits {
  u64 known[kRegisterBitWords];
  u64 plain[kRegisterBitWords];
};

inline bool RegisterBitTest(const u64* words, u32 index) {
  return ((words[index >> 6] >> (index & 63)) & 1) != 0;
}

constexpr u32 RegisterIndex(Register reg) {
  return std::to_underlying(reg);
}

// Word level "is any bit in [first, last] set", so a shader constant run costs O(range / 64).
bool RegisterBitTestRange(const u64* words, u32 first, u32 last) {
  u32 first_word = first >> 6;
  u32 last_word = last >> 6;
  u32 first_bit = first & 63;
  u32 last_bit = last & 63;
  if (first_word == last_word) {
    u32 bit_count = last_bit - first_bit + 1;
    u64 mask = bit_count == 64 ? UINT64_MAX : ((UINT64_C(1) << bit_count) - 1) << first_bit;
    return (words[first_word] & mask) != 0;
  }
  if (words[first_word] & (UINT64_MAX << first_bit)) {
    return true;
  }
  for (u32 word = first_word + 1; word < last_word; ++word) {
    if (words[word]) {
      return true;
    }
  }
  u64 last_mask = last_bit == 63 ? UINT64_MAX : ((UINT64_C(1) << (last_bit + 1)) - 1);
  return (words[last_word] & last_mask) != 0;
}

inline bool IsShaderConstantRange(u32 first, u32 last) {
  return (first >= RegisterIndex(Register::SHADER_CONSTANT_000_X) &&
          last <= RegisterIndex(Register::SHADER_CONSTANT_511_W)) ||
         (first >= RegisterIndex(Register::SHADER_CONSTANT_BOOL_000_031) &&
          last <= RegisterIndex(Register::SHADER_CONSTANT_LOOP_31)) ||
         (first >= RegisterIndex(Register::SHADER_CONSTANT_FETCH_00_0) &&
          last <= RegisterIndex(Register::SHADER_CONSTANT_FETCH_31_5));
}

const RegisterClassBits& BuildRegisterClassBits() {
  static const RegisterClassBits bits = [] {
    RegisterClassBits b{};
    for (u32 i = 0; i < RegisterFile::kRegisterCount; ++i) {
      if (!RegisterFile::GetRegisterInfo(i)) {
        continue;
      }
      b.known[i >> 6] |= UINT64_C(1) << (i & 63);
      b.plain[i >> 6] |= UINT64_C(1) << (i & 63);
    }
    auto exclude = [&b](Register first, Register last) {
      for (u32 i = RegisterIndex(first); i <= RegisterIndex(last) && i < RegisterFile::kRegisterCount;
           ++i) {
        b.plain[i >> 6] &= ~(UINT64_C(1) << (i & 63));
      }
    };
    exclude(Register::SCRATCH_REG0, Register::SCRATCH_REG7);
    exclude(Register::COHER_STATUS_HOST, Register::COHER_STATUS_HOST);
    exclude(Register::DC_LUT_RW_INDEX, Register::DC_LUT_RW_INDEX);
    exclude(Register::DC_LUT_SEQ_COLOR, Register::DC_LUT_SEQ_COLOR);
    exclude(Register::DC_LUT_PWL_DATA, Register::DC_LUT_PWL_DATA);
    exclude(Register::DC_LUT_30_COLOR, Register::DC_LUT_30_COLOR);
    exclude(Register::SHADER_CONSTANT_000_X, Register::SHADER_CONSTANT_511_W);
    exclude(Register::SHADER_CONSTANT_BOOL_000_031, Register::SHADER_CONSTANT_LOOP_31);
    exclude(Register::SHADER_CONSTANT_FETCH_00_0, Register::SHADER_CONSTANT_FETCH_31_5);
    // THP8 (22734565): the Vulkan driver counts writes to the render target state registers for
    // the render target state census and reuse; the bulk store would hide them.
    for (Register reg : {Register::RB_SURFACE_INFO, Register::RB_DEPTH_INFO,
                         Register::RB_COLOR_INFO, Register::RB_COLOR1_INFO,
                         Register::RB_COLOR2_INFO, Register::RB_COLOR3_INFO,
                         Register::RB_COLOR_MASK, Register::RB_DEPTHCONTROL,
                         Register::RB_MODECONTROL, Register::PA_SC_WINDOW_OFFSET,
                         Register::PA_SC_WINDOW_SCISSOR_TL, Register::PA_SC_WINDOW_SCISSOR_BR,
                         Register::PA_SC_SCREEN_SCISSOR_TL, Register::PA_SC_SCREEN_SCISSOR_BR,
                         Register::PA_CL_CLIP_CNTL, Register::PA_CL_VTE_CNTL,
                         Register::PA_CL_VPORT_YOFFSET, Register::PA_CL_VPORT_YSCALE,
                         Register::PA_SU_SC_MODE_CNTL, Register::PA_SU_VTX_CNTL}) {
      exclude(reg, reg);
    }
    return b;
  }();
  return bits;
}

// Null until the first batch with gpu.xenos.cp_fastpath on, so a default run never builds it.
const RegisterClassBits* g_register_class_bits = nullptr;

// Below this a run is stored with plain loads and stores; copy_and_swap only pays over several.
constexpr u32 kBulkCopyMinRun = 4;

// 1 Hz parse mix instrument (gpu.xenos.cp_fastpath_stats), command processor thread only.
struct CpParseStats {
  u64 packets = 0;
  u64 type0_packets = 0;
  u64 type1_packets = 0;
  u64 type3_packets = 0;
  u64 regs_total = 0;
  u64 regs_bulk = 0;
  u64 type0_sequential_packets = 0;
  u64 type0_sequential_regs = 0;
  u64 type0_repeat_packets = 0;
  u64 type0_repeat_regs = 0;
  u64 type0_constant_range_packets = 0;
  u64 type0_constant_range_regs = 0;
};
CpParseStats g_cp_stats;
u64 g_cp_stats_last_tick = 0;

}  // namespace

CommandProcessor::CommandProcessor(XenosGraphicsDriverBase* graphics_system, const TitleInfo& info,
                                   IPhysicalMemory& memory, IPhysicalWriteWatch& watch,
                                   IGuestInterrupts& interrupts)
    : title_info_(info),
      physical_memory_(memory),
      write_watch_(watch),
      guest_interrupts_(interrupts),
      graphics_system_(graphics_system),
      register_file_(graphics_system_->GetRegisterFile()),
      parse_regs_(graphics_system_->GetRegisterFile()),
      worker_running_(true),
      write_ptr_index_event_(rex::platform::Event::CreateAutoResetEvent(false)),
      write_ptr_index_(0) {
  REX_ASSERT(write_ptr_index_event_ != nullptr);
  guest_gpu_lifecycle_ = graphics_system_ ? graphics_system_->GetGuestGpuLifecycle() : nullptr;
  if (!guest_gpu_lifecycle_) {
    guest_gpu_lifecycle_ = std::make_shared<GuestGpuLifecycle>(false);
  }
}

CommandProcessor::~CommandProcessor() = default;

bool CommandProcessor::Initialize() {
  for (u32 i = 0; i < 256; ++i) {
    u32 value = i * 0x3FF / 0xFF;
    xenos::reg::DC_LUT_30_COLOR& gamma_ramp_entry = gamma_ramp_256_entry_table_[i];
    gamma_ramp_entry.color_10_blue = value;
    gamma_ramp_entry.color_10_green = value;
    gamma_ramp_entry.color_10_red = value;
  }
  for (u32 i = 0; i < 128; ++i) {
    xenos::reg::DC_LUT_PWL_DATA gamma_ramp_entry = {};
    gamma_ramp_entry.base = (i * 0xFFFF / 0x7F) & ~UINT32_C(0x3F);
    gamma_ramp_entry.delta = i < 0x7F ? 0x200 : 0;
    for (u32 j = 0; j < 3; ++j) {
      gamma_ramp_pwl_rgb_[i][j] = gamma_ramp_entry;
    }
  }

  worker_running_ = true;
  auto thread = guest_interrupts_.StartHostThread("GPU Commands", [this](const std::stop_token&) {
    worker_thread_id_ = std::this_thread::get_id();
    // THP8 (a38c1772): a strict worker latches an escaping exception instead of terminating.
    if (!strict_shader_pack()) {
      WorkerThreadMain();
      return;
    }
    try {
      WorkerThreadMain();
    } catch (...) {
      ReportFatalGuestGpuError({GuestGpuFatalReason::kSetupFailed, 1});
    }
  });
  if (!thread) {
    ReportFatalGuestGpuError({GuestGpuFatalReason::kWorkerCreateFailed});
    worker_running_ = false;
    REXGPU_ERROR("Unable to start the command processor thread, {}", thread.error().message);
    return false;
  }
  worker_thread_ = std::move(*thread);

  return true;
}

void CommandProcessor::Shutdown() {
  worker_running_ = false;
  write_ptr_index_event_->Set();
  worker_thread_ = ScopeGuard();
}

void CommandProcessor::InitializeShaderStorage(
    [[maybe_unused]] const std::filesystem::path& cache_root, [[maybe_unused]] u32 title_id,
    [[maybe_unused]] bool blocking) {}

bool CommandProcessor::AcquireOcclusionQueryIndex(u32& host_index_out) {
  if (occlusion_query_cursor_ >= kMaxOcclusionQueries) {
    occlusion_query_cursor_ = 0;
  }
  host_index_out = occlusion_query_cursor_++;
  return true;
}

void CommandProcessor::InvalidateAllVertexBufferResidency() {
  vertex_buffers_in_sync_[0] = 0;
  vertex_buffers_in_sync_[1] = 0;
}

void CommandProcessor::InvalidateVertexBufferResidency(u32 vfetch_index) {
  if (vfetch_index >= kVertexFetchCount) {
    return;
  }
  vertex_buffers_in_sync_[vfetch_index >> 6] &= ~(static_cast<u64>(1) << (vfetch_index & 63));
}

void CommandProcessor::InvalidateVertexBufferResidencyRange(u32 first_vfetch, u32 last_vfetch) {
  if (first_vfetch > last_vfetch) {
    std::swap(first_vfetch, last_vfetch);
  }
  if (first_vfetch >= kVertexFetchCount) {
    return;
  }
  last_vfetch = std::min(last_vfetch, static_cast<u32>(kVertexFetchCount - 1));
  for (u32 vfetch_index = first_vfetch; vfetch_index <= last_vfetch; ++vfetch_index) {
    InvalidateVertexBufferResidency(vfetch_index);
  }
}

bool CommandProcessor::IsWorkerThread() {
  return worker_thread_id_.load() == std::this_thread::get_id();
}

bool CommandProcessor::HasPendingFns() {
  std::lock_guard lock(pending_mutex_);
  return !pending_fns_.empty();
}

void CommandProcessor::RunPendingFns() {
  while (true) {
    rex::MoveOnlyFunction<void()> fn;
    {
      std::lock_guard lock(pending_mutex_);
      if (pending_fns_.empty()) {
        return;
      }
      fn = std::move(pending_fns_.front());
      pending_fns_.pop();
    }
    // THP8 (5c9f4da3): deferred work reaches into driver state, so the issue stage idles first.
    PipelineDrain(kDrainPendingFn);
    fn();
  }
}

void CommandProcessor::CallInThread(rex::MoveOnlyFunction<void()> fn) {
  if (!HasPendingFns() && IsWorkerThread()) {
    fn();
    return;
  }
  {
    std::lock_guard lock(pending_mutex_);
    pending_fns_.push(std::move(fn));
  }
  write_ptr_index_event_->Set();
}

void CommandProcessor::CallInThreadAndWait(rex::MoveOnlyFunction<void()> fn) {
  if (!worker_running_ || IsWorkerThread()) {
    fn();
    return;
  }
  platform::Fence fence;
  CallInThread([&fn, &fence]() {
    fn();
    fence.Signal();
  });
  fence.Wait();
}

void CommandProcessor::CallInThreadNoWait(rex::MoveOnlyFunction<void()> fn) {
  if (!worker_running_ || IsWorkerThread()) {
    fn();
    return;
  }
  CallInThread(std::move(fn));
}

void CommandProcessor::ClearCaches() {}

void CommandProcessor::InvalidateGPUMemory() {}

ReadbackResolveMode CommandProcessor::GetReadbackResolveMode(
    bool legacy_readback_resolve_enabled) const {
  const XenosSettings& xenos_settings = GetXenosSettings();
  ReadbackResolveMode shared_mode = ParseReadbackResolveMode(xenos_settings.readback_resolve.Get());
  bool shared_mode_overrides_legacy =
      shared_mode != ReadbackResolveMode::kDisabled ||
      xenos_settings.readback_resolve.GetLayer() != SettingLayer::kDefault;
  if (shared_mode_overrides_legacy) {
    return shared_mode;
  }
  return legacy_readback_resolve_enabled ? ReadbackResolveMode::kFast
                                         : ReadbackResolveMode::kDisabled;
}

bool CommandProcessor::IsReadbackMemexportEnabled() const {
  if (driver_readback_memexport_ != nullptr &&
      driver_readback_memexport_->GetLayer() != SettingLayer::kDefault) {
    return driver_readback_memexport_->Get();
  }
  return GetXenosSettings().readback_memexport.Get();
}

const XenosSettings& CommandProcessor::GetXenosSettings() const {
  return *graphics_system_;
}

void CommandProcessor::SetDesiredSwapPostEffect(SwapPostEffect swap_post_effect) {
  if (swap_post_effect_desired_ == swap_post_effect) {
    return;
  }
  swap_post_effect_desired_ = swap_post_effect;
  CallInThread([this, swap_post_effect]() { swap_post_effect_actual_ = swap_post_effect; });
}

void CommandProcessor::WorkerThreadMain() {
  if (!SetupContext()) {
    // THP8 (a38c1772): strict setup failure latches; the host relay stops the process.
    if (strict_shader_pack()) {
      ReportFatalGuestGpuError({GuestGpuFatalReason::kSetupFailed});
      return;
    }
    REXGPU_FATAL("Unable to setup command processor internal state");
  }
  if (strict_shader_pack()) {
    if (HasFatalGuestGpuError()) {
      return;
    }
    guest_gpu_lifecycle_->PublishReady();
  }

  // THP8 (5c9f4da3): the issue stage starts once the driver context exists and stops before it is
  // torn down.
  PipelineStart();

  while (worker_running_) {
    RunPendingFns();

    u32 write_ptr_index = write_ptr_index_.load();
    if (write_ptr_index == 0xBAADF00D || read_ptr_index_ == write_ptr_index) {
      REX_PROFILE_SCOPE_TEXT("gpu", "rex::gpu::CommandProcessor::Stall");
      PrepareForWait();
      do {
        const int wait_time_ms = 5;
        rex::platform::Wait(write_ptr_index_event_.get(), true,
                            std::chrono::milliseconds(wait_time_ms));
        write_ptr_index = write_ptr_index_.load();
      } while (worker_running_ && !HasPendingFns() &&
               (write_ptr_index == 0xBAADF00D || read_ptr_index_ == write_ptr_index));
      ReturnFromWait();
      if (!worker_running_ || HasPendingFns()) {
        continue;
      }
    }
    REX_ASSERT(read_ptr_index_ != write_ptr_index);

    read_ptr_index_ = ExecutePrimaryBuffer(read_ptr_index_, write_ptr_index);

    if (read_ptr_writeback_ptr_) {
      StoreReleaseHost(physical_memory_, read_ptr_writeback_ptr_, read_ptr_index_);
    }
  }

  RunPendingFns();
  PipelineStop();
  ShutdownContext();
}

// THP8 (5c9f4da3): two stage command processor. cp_work_us on this title is two sequential stages,
// about 15.3 ms issuing draws and 2.9 ms parsing the rest; this overlaps them so the frame becomes
// the larger one. The parse stage keeps its own register file and sends the register delta since
// the previous draw, then the draw. Any packet that observes GPU progress drains the stream before
// it runs, so nothing the guest can see moves relative to the work it was ordered against.
void CommandProcessor::PipelineStart() {
  const XenosSettings& settings = GetXenosSettings();
  pipeline_enabled_ = settings.cp_pipeline.Get();
  parse_regs_ = register_file_;
  if (!pipeline_enabled_) {
    return;
  }

  // The parse stage's register file starts as an exact copy of the issue stage's.
  parse_register_file_ = std::make_unique<xenos::RegisterFile>();
  std::memcpy(parse_register_file_->values, register_file_->values,
              sizeof(parse_register_file_->values));
  parse_regs_ = parse_register_file_.get();

  // An inline shader load carries up to 0xFFFF dwords, so the queue must hold one whole command.
  u32 log2_words = std::clamp(settings.cp_pipeline_ring_log2.Get(), u32(18), u32(26));
  pipeline_ring_.Init(log2_words);
  pipeline_ring_.set_drain_spin_extra_us(settings.cp_pipeline_drain_spin_us.Get());
  pipeline_ring_.set_spins(settings.cp_pipeline_consumer_spin_us.Get(),
                           settings.cp_pipeline_producer_spin_us.Get());
  pipeline_ring_.set_early_wake_words(settings.cp_pipeline_early_wake_words.Get());
  pipeline_census_ = settings.cp_delta_census.Get();
  pipeline_timers_ = settings.cp_pipeline_timers.Get();
  pipeline_batch_ = std::max(settings.cp_pipeline_batch.Get(), u32(1));
  pipeline_swap_drain_ = settings.cp_pipeline_swap_drain.Get();
  pipeline_delta_.Init(xenos::RegisterFile::kRegisterCount);
  pipeline_delta_.set_merge_gap(settings.cp_pipeline_run_gap.Get());
  pipeline_consumer_scratch_.resize(0x10000);

  try {
    pipeline_thread_ = std::thread(&CommandProcessor::PipelineThreadMain, this);
  } catch (const std::system_error& error) {
    REXGPU_ERROR("Failed to start the command processor issue stage: {}", error.what());
    pipeline_enabled_ = false;
    parse_regs_ = register_file_;
    parse_register_file_.reset();
    return;
  }
  REXGPU_INFO("cp-pipeline: issue stage started, queue {} words, consumer spin {} us, producer "
              "spin {} us",
              pipeline_ring_.capacity(), settings.cp_pipeline_consumer_spin_us.Get(),
              settings.cp_pipeline_producer_spin_us.Get());
}

void CommandProcessor::PipelineStop() {
  if (!pipeline_enabled_) {
    return;
  }
  PipelineDrain(kDrainShutdown);
  pipeline_ring_.Stop();
  if (pipeline_thread_.joinable()) {
    pipeline_thread_.join();
  }
  pipeline_enabled_ = false;
  parse_regs_ = register_file_;
}

void CommandProcessor::PipelineFlushRegs() {
  if (pipeline_gamma_dirty_256_) {
    pipeline_ring_.Reserve(cp_pipeline::kGammaRampWords);
    pipeline_ring_.Put(cp_pipeline::kCmdGammaRamp);
    pipeline_ring_.Put(0);
    pipeline_gamma_dirty_256_ = false;
  }
  if (pipeline_gamma_dirty_pwl_) {
    pipeline_ring_.Reserve(cp_pipeline::kGammaRampWords);
    pipeline_ring_.Put(cp_pipeline::kCmdGammaRamp);
    pipeline_ring_.Put(1);
    pipeline_gamma_dirty_pwl_ = false;
  }
  if (pipeline_delta_.empty()) {
    return;
  }
  // One command per coalesced run, each bounded by the register file, so a reservation always
  // fits however many registers the title wrote since the last draw.
  const u64 emit_tick = pipeline_census_ ? Clock::GetHostTickCount() : 0;
  const u32* values = parse_regs_->values;
  pipeline_delta_.Emit([&](u32 start, u32 count) {
    pipeline_ring_.Reserve(cp_pipeline::kRegRunHeaderWords + count);
    pipeline_ring_.Put(cp_pipeline::kCmdRegRun);
    pipeline_ring_.Put(start);
    pipeline_ring_.Put(count);
    pipeline_ring_.PutBlock(values + start, count);
  });
  if (pipeline_census_) {
    pipeline_emit_ticks_ += Clock::GetHostTickCount() - emit_tick;
  }
  pipeline_delta_words_ += pipeline_delta_.last_emitted();
  pipeline_delta_runs_ += pipeline_delta_.last_run_count();
}

void CommandProcessor::PipelineDrain(PipelineDrainReason reason) {
  if (!pipeline_enabled_) {
    return;
  }
  PipelineFlushRegs();
  pipeline_ring_.Drain();
  ++pipeline_drains_;
  ++pipeline_drain_reasons_[static_cast<size_t>(reason)];
}

void CommandProcessor::PipelineNoteRareDrain() {
  ++pipeline_rare_drains_;
  PipelineDrain(kDrainRare);
}

void CommandProcessor::ApplyRegisterRun(u32 start, const u32* values, u32 count) {
  std::memcpy(register_file_->values + start, values, static_cast<size_t>(count) * sizeof(u32));
}

void CommandProcessor::PipelineThreadMain() {
  rex::platform::SetCurrentThreadName("GPU Issue");
  IndexBuffer index_buffer_info;
  while (true) {
    if (!pipeline_ring_.WaitForWork()) {
      if (pipeline_ring_.stopped()) {
        break;
      }
      continue;
    }
    while (pipeline_ring_.consumer_available()) {
      const u32 cmd = pipeline_ring_.Get();
      switch (cmd) {
        case cp_pipeline::kCmdRegRun: {
          const u32 run_start = pipeline_ring_.Get();
          const u32 run_count = pipeline_ring_.Get();
          const u32* run_values = pipeline_ring_.GetContiguous(run_count);
          if (!run_values) {
            pipeline_ring_.GetBlock(pipeline_consumer_scratch_.data(), run_count);
            run_values = pipeline_consumer_scratch_.data();
          }
          if (pipeline_timers_) {
            const u64 apply_tick = Clock::GetHostTickCount();
            ApplyRegisterRun(run_start, run_values, run_count);
            pipeline_apply_ticks_ += Clock::GetHostTickCount() - apply_tick;
          } else {
            ApplyRegisterRun(run_start, run_values, run_count);
          }
        } break;

        case cp_pipeline::kCmdDraw: {
          const auto prim_type = static_cast<xenos::PrimitiveType>(pipeline_ring_.Get());
          const u32 index_count = pipeline_ring_.Get();
          const u32 flags = pipeline_ring_.Get();
          index_buffer_info.format = static_cast<xenos::IndexFormat>(pipeline_ring_.Get());
          index_buffer_info.endianness = static_cast<xenos::Endian>(pipeline_ring_.Get());
          index_buffer_info.count = pipeline_ring_.Get();
          index_buffer_info.guest_base = pipeline_ring_.Get();
          index_buffer_info.length = pipeline_ring_.Get();
          // The draw marker and viz query condition words of the public layout are not produced
          // by this port yet; they are carried as zero.
          for (u32 i = 0; i < 6; ++i) {
            pipeline_ring_.Get();
          }
          const bool is_indexed = (flags & 1) != 0;
          const bool major_mode_explicit = (flags & 2) != 0;
          const u64 issue_tick = pipeline_timers_ ? Clock::GetHostTickCount() : 0;
          if (!IssueDraw(prim_type, index_count, is_indexed ? &index_buffer_info : nullptr,
                         major_mode_explicit)) {
            REXGPU_ERROR("cp-pipeline: IssueDraw failed in the issue stage (prim_type={})",
                         static_cast<u32>(prim_type));
          }
          if (pipeline_timers_) {
            pipeline_issue_ticks_ += Clock::GetHostTickCount() - issue_tick;
          }
          pipeline_ring_.MaybeConsumed();
        } break;

        case cp_pipeline::kCmdLoadShader: {
          const auto shader_type = static_cast<xenos::ShaderType>(pipeline_ring_.Get());
          const u32 guest_address = pipeline_ring_.Get();
          const u32 dword_count = pipeline_ring_.Get();
          const u32 inlined = pipeline_ring_.Get();
          const u32* host_address;
          if (inlined) {
            const u32* contiguous = pipeline_ring_.GetContiguous(dword_count);
            if (contiguous) {
              host_address = contiguous;
            } else {
              pipeline_ring_.GetBlock(pipeline_consumer_scratch_.data(), dword_count);
              host_address = pipeline_consumer_scratch_.data();
            }
          } else {
            host_address = GetPhysicalForRead<u32>(physical_memory_, guest_address,
                                                   dword_count * sizeof(u32));
          }
          if (!host_address) {
            break;
          }
          Shader* shader = LoadShader(shader_type, guest_address, host_address, dword_count);
          if (shader_type == xenos::ShaderType::kVertex) {
            active_vertex_shader_ = shader;
          } else if (shader_type == xenos::ShaderType::kPixel) {
            active_pixel_shader_ = shader;
          }
        } break;

        case cp_pipeline::kCmdSwap: {
          const u32 frontbuffer_ptr = pipeline_ring_.Get();
          const u32 frontbuffer_width = pipeline_ring_.Get();
          const u32 frontbuffer_height = pipeline_ring_.Get();
          IssueSwap(frontbuffer_ptr, frontbuffer_width, frontbuffer_height);
        } break;

        case cp_pipeline::kCmdPrimaryEnd:
          OnPrimaryBufferEnd();
          break;

        case cp_pipeline::kCmdGammaRamp:
          if (pipeline_ring_.Get() == 0) {
            OnGammaRamp256EntryTableValueWritten();
          } else {
            OnGammaRampPWLValueWritten();
          }
          break;

        case cp_pipeline::kCmdMemStore: {
          const u32 mem_addr = pipeline_ring_.Get();
          const u32 data_value = pipeline_ring_.Get();
          StoreRelease(physical_memory_, mem_addr, data_value);
        } break;

        case cp_pipeline::kCmdScratchWrite: {
          const u32 mem_addr = pipeline_ring_.Get();
          const u32 value = pipeline_ring_.Get();
          StoreReleaseHost(physical_memory_, mem_addr, value);
        } break;

        default:
          REXGPU_ERROR("cp-pipeline: unknown command {} in the issue stream", cmd);
          REX_ASSERT_ALWAYS();
          break;
      }
    }
    pipeline_ring_.Consumed();
  }
}

void CommandProcessor::PipelineReportFrame() {
  if (!pipeline_enabled_) {
    return;
  }
  const u64 frequency = Clock::GetHostTickFrequency();
  const auto to_us = [frequency](u64 ticks) -> i64 {
    return frequency ? static_cast<i64>(ticks * 1000000 / frequency) : 0;
  };
  REX_PERF_ADD("cp_pipeline_draws", static_cast<i64>(pipeline_draws_));
  REX_PERF_ADD("cp_pipeline_drains", static_cast<i64>(pipeline_drains_));
  REX_PERF_ADD("cp_pipeline_rare_drains", static_cast<i64>(pipeline_rare_drains_));
  REX_PERF_ADD("cp_pipeline_wait_polls", static_cast<i64>(pipeline_wait_polls_));
  REX_PERF_ADD("cp_pipeline_wait_drains", static_cast<i64>(pipeline_wait_drains_));
  REX_PERF_ADD("cp_pipeline_delta_words", static_cast<i64>(pipeline_delta_words_));
  REX_PERF_ADD("cp_pipeline_delta_runs", static_cast<i64>(pipeline_delta_runs_));
  REX_PERF_ADD("cp_pipeline_batches", static_cast<i64>(pipeline_ring_.publishes()));
  REX_PERF_ADD("cp_pipeline_consumer_parks", static_cast<i64>(pipeline_ring_.consumer_parks()));
  REX_PERF_ADD("cp_pipeline_producer_parks", static_cast<i64>(pipeline_ring_.producer_parks()));
  REX_PERF_ADD("cp_pipeline_consumer_wait_us", to_us(pipeline_ring_.consumer_wait_ticks()));
  REX_PERF_ADD("cp_pipeline_producer_wait_us", to_us(pipeline_ring_.producer_wait_ticks()));

  // Logged once a second, not once a frame, so the log does not flood the sample window.
  if (pipeline_census_) {
    ++census_.frames;
    census_.draws += pipeline_draws_;
    census_.drains += pipeline_drains_;
    census_.rare_drains += pipeline_rare_drains_;
    census_.delta_words += pipeline_delta_words_;
    census_.delta_runs += pipeline_delta_runs_;
    census_.batches += pipeline_ring_.publishes();
    census_.consumer_parks += pipeline_ring_.consumer_parks();
    census_.producer_parks += pipeline_ring_.producer_parks();
    census_.consumer_wait_ticks += pipeline_ring_.consumer_wait_ticks();
    census_.producer_wait_ticks += pipeline_ring_.producer_wait_ticks();
    census_.wait_polls += pipeline_wait_polls_;
    census_.wait_drains += pipeline_wait_drains_;
    census_.emit_ticks += pipeline_emit_ticks_;
    census_.apply_ticks += pipeline_apply_ticks_;
    census_.issue_ticks += pipeline_issue_ticks_;
    for (u32 i = 0; i < kDrainReasonCount; ++i) {
      census_.reasons[i] += pipeline_drain_reasons_[i];
    }
    if (census_.frames >= 60 && census_.draws) {
      const double f = double(census_.frames);
      REXGPU_INFO(
          "cp-pipeline[{} frames, per frame]: draws={:.0f} drains={:.1f} (rare={:.1f}) "
          "batches={:.0f} runs={:.0f} words/draw={:.1f} bytes/draw={:.1f} runs/draw={:.2f} "
          "consumer_parks={:.1f} consumer_wait_us={:.0f} producer_parks={:.1f} "
          "producer_wait_us={:.0f} wait_polls={:.0f} emit_us={:.0f} apply_us={:.0f} "
          "issue_draw_us={:.0f}",
          census_.frames, double(census_.draws) / f, double(census_.drains) / f,
          double(census_.rare_drains) / f, double(census_.batches) / f,
          double(census_.delta_runs) / f, double(census_.delta_words) / double(census_.draws),
          4.0 * double(census_.delta_words) / double(census_.draws),
          double(census_.delta_runs) / double(census_.draws), double(census_.consumer_parks) / f,
          double(to_us(census_.consumer_wait_ticks)) / f, double(census_.producer_parks) / f,
          double(to_us(census_.producer_wait_ticks)) / f, double(census_.wait_polls) / f,
          double(to_us(census_.emit_ticks)) / f, double(to_us(census_.apply_ticks)) / f,
          double(to_us(census_.issue_ticks)) / f);
      REXGPU_INFO(
          "cp-pipeline drains/frame: interrupt={:.2f} reg_to_mem={:.2f} mem_write={:.2f} "
          "cond_write={:.2f} event={:.2f} event_shd={:.2f} event_ext={:.2f} event_zpd={:.2f} "
          "viz={:.2f} wait={:.2f} swap={:.2f} frame_end={:.2f} pending_fn={:.2f}",
          double(census_.reasons[kDrainInterrupt]) / f, double(census_.reasons[kDrainRegToMem]) / f,
          double(census_.reasons[kDrainMemWrite]) / f, double(census_.reasons[kDrainCondWrite]) / f,
          double(census_.reasons[kDrainEventWrite]) / f,
          double(census_.reasons[kDrainEventWriteShd]) / f,
          double(census_.reasons[kDrainEventWriteExt]) / f,
          double(census_.reasons[kDrainEventWriteZpd]) / f,
          double(census_.reasons[kDrainVizQuery]) / f,
          double(census_.reasons[kDrainWaitRegMem]) / f,
          double(census_.reasons[kDrainSwapCmd]) / f, double(census_.reasons[kDrainFrameEnd]) / f,
          double(census_.reasons[kDrainPendingFn]) / f);
      census_ = PipelineCensus{};
    }
  }

  pipeline_draws_ = 0;
  pipeline_drains_ = 0;
  pipeline_rare_drains_ = 0;
  pipeline_wait_polls_ = 0;
  pipeline_wait_drains_ = 0;
  pipeline_emit_ticks_ = 0;
  pipeline_apply_ticks_ = 0;
  pipeline_issue_ticks_ = 0;
  pipeline_delta_words_ = 0;
  pipeline_delta_runs_ = 0;
  for (u64& reason : pipeline_drain_reasons_) {
    reason = 0;
  }
  pipeline_ring_.ResetStats();
}

bool CommandProcessor::SetupContext() {
  return true;
}

void CommandProcessor::ShutdownContext() {}

void CommandProcessor::InitializeRingBuffer(u32 ptr, u32 size_log2) {
  CallInThreadNoWait([this, ptr, size_log2]() {
    read_ptr_index_ = 0;
    primary_buffer_ptr_ = ptr;
    primary_buffer_size_ = static_cast<u32>(1) << (size_log2 + 3);
  });
}

void CommandProcessor::EnableReadPointerWriteBack(u32 ptr, u32 block_size_log2) {
  CallInThreadNoWait([this, ptr, block_size_log2]() {
    read_ptr_writeback_ptr_ = ptr;
    read_ptr_update_freq_ = static_cast<u32>(1) << block_size_log2 >> 2;
  });
}

void CommandProcessor::UpdateWritePointer(u32 value) {
  write_ptr_index_ = value;
  write_ptr_index_event_->Set();
}

u32 CommandProcessor::ReadRegisterValue(u32 index) const {
  if (index < xenos::RegisterFile::kRegisterCount) {
    return parse_regs_->values[index];
  }
  auto it = extended_register_values_.find(index);
  return it != extended_register_values_.end() ? it->second : 0;
}

void CommandProcessor::WriteRegister(u32 index, u32 value) {
  xenos::RegisterFile& regs = *parse_regs_;  // THP8 (5c9f4da3): the parse stage's view
  if (index >= xenos::RegisterFile::kRegisterCount) {
    auto [it, inserted] = extended_register_values_.insert_or_assign(index, value);
    (void)it;
    if (inserted) {
      REXGPU_WARN("register index {} is out of bounds and stored as an extended register", index);
    }
    return;
  }

  if (pipeline_enabled_) {
    pipeline_delta_.NoteOne(index);
  }
  // Volatile for the WAIT_REG_MEM loop.
  const_cast<volatile u32&>(regs.values[index]) = value;
  // THP8 (a4fe91a1): the fastpath answers the same question from a bit table.
  const bool known = g_cp_fastpath_reg_info ? RegisterBitTest(g_register_class_bits->known, index)
                                            : regs.GetRegisterInfo(index) != nullptr;
  if (!known) {
    REXGPU_WARN_ONCE(unknown_write_once_, index, "GPU: Write to unknown register ({:04X} = {:08X})",
                     index, value);
  }

  if (index >= std::to_underlying(xenos::Register::SCRATCH_REG0) &&
      index <= std::to_underlying(xenos::Register::SCRATCH_REG7)) {
    u32 scratch_reg = index - std::to_underlying(xenos::Register::SCRATCH_REG0);
    if ((1 << scratch_reg) & regs.values[std::to_underlying(xenos::Register::SCRATCH_UMSK)]) {
      u32 scratch_addr = regs.values[std::to_underlying(xenos::Register::SCRATCH_ADDR)];
      u32 mem_addr = scratch_addr + (scratch_reg * 4);
      if (pipeline_enabled_) {
        // THP8 (5c9f4da3): the guest polls this for GPU progress, so it is ordered through the
        // stream instead of becoming visible ahead of draws the parse stage already passed.
        pipeline_ring_.Reserve(cp_pipeline::kScratchWriteWords);
        pipeline_ring_.Put(cp_pipeline::kCmdScratchWrite);
        pipeline_ring_.Put(mem_addr);
        pipeline_ring_.Put(value);
        pipeline_ring_.Publish();
      } else {
        StoreReleaseHost(physical_memory_, mem_addr, value);
      }
    }
  } else {
    switch (index) {
      // A COHER write sets the dirty flag so the next WAIT_REG_MEM blocks until memory syncs.
      case std::to_underlying(xenos::Register::COHER_STATUS_HOST): {
        const_cast<volatile u32&>(regs.values[index]) |= UINT32_C(0x80000000);
      } break;

      case std::to_underlying(xenos::Register::DC_LUT_RW_INDEX): {
        gamma_ramp_rw_component_ = 0;
      } break;

      case std::to_underlying(xenos::Register::DC_LUT_SEQ_COLOR): {
        REX_ASSERT((regs[std::to_underlying(xenos::Register::DC_LUT_RW_MODE)] & 0b1) == 0);
        auto gamma_ramp_rw_index = regs.Get<xenos::reg::DC_LUT_RW_INDEX>();
        // DC_LUT_SEQ_COLOR is ordered red, green, blue but the write enable mask blue, green, red.
        bool write_gamma_ramp_component =
            (regs[std::to_underlying(xenos::Register::DC_LUT_WRITE_EN_MASK)] &
             (UINT32_C(1) << (2 - gamma_ramp_rw_component_))) != 0;
        if (write_gamma_ramp_component) {
          xenos::reg::DC_LUT_30_COLOR& gamma_ramp_entry =
              gamma_ramp_256_entry_table_[gamma_ramp_rw_index.rw_index];
          // Bits 0:5 are hardwired to zero.
          u32 gamma_ramp_seq_color = regs.Get<xenos::reg::DC_LUT_SEQ_COLOR>().seq_color >> 6;
          switch (gamma_ramp_rw_component_) {
            case 0:
              gamma_ramp_entry.color_10_red = gamma_ramp_seq_color;
              break;
            case 1:
              gamma_ramp_entry.color_10_green = gamma_ramp_seq_color;
              break;
            case 2:
              gamma_ramp_entry.color_10_blue = gamma_ramp_seq_color;
              break;
            default:
              REX_UNHANDLED_CASE(gamma_ramp_rw_component_);
              break;
          }
        }
        if (++gamma_ramp_rw_component_ >= 3) {
          gamma_ramp_rw_component_ = 0;
          xenos::reg::DC_LUT_RW_INDEX new_gamma_ramp_rw_index = gamma_ramp_rw_index;
          ++new_gamma_ramp_rw_index.rw_index;
          WriteRegister(std::to_underlying(xenos::Register::DC_LUT_RW_INDEX),
                        std::bit_cast<u32>(new_gamma_ramp_rw_index));
        }
        if (write_gamma_ramp_component) {
          if (pipeline_enabled_) {
            pipeline_gamma_dirty_256_ = true;
          } else {
            OnGammaRamp256EntryTableValueWritten();
          }
        }
      } break;

      case std::to_underlying(xenos::Register::DC_LUT_PWL_DATA): {
        REX_ASSERT((regs[std::to_underlying(xenos::Register::DC_LUT_RW_MODE)] & 0b1) != 0);
        auto gamma_ramp_rw_index = regs.Get<xenos::reg::DC_LUT_RW_INDEX>();
        // Bit 7 of the index is ignored for PWL.
        u32 gamma_ramp_rw_index_pwl = gamma_ramp_rw_index.rw_index & 0x7F;
        bool write_gamma_ramp_component =
            (regs[std::to_underlying(xenos::Register::DC_LUT_WRITE_EN_MASK)] &
             (UINT32_C(1) << (2 - gamma_ramp_rw_component_))) != 0;
        if (write_gamma_ramp_component) {
          xenos::reg::DC_LUT_PWL_DATA& gamma_ramp_entry =
              gamma_ramp_pwl_rgb_[gamma_ramp_rw_index_pwl][gamma_ramp_rw_component_];
          auto gamma_ramp_value = regs.Get<xenos::reg::DC_LUT_PWL_DATA>();
          // Bits 0:5 are hardwired to zero.
          gamma_ramp_entry.base = gamma_ramp_value.base & ~UINT32_C(0x3F);
          gamma_ramp_entry.delta = gamma_ramp_value.delta & ~UINT32_C(0x3F);
        }
        if (++gamma_ramp_rw_component_ >= 3) {
          gamma_ramp_rw_component_ = 0;
          xenos::reg::DC_LUT_RW_INDEX new_gamma_ramp_rw_index = gamma_ramp_rw_index;
          new_gamma_ramp_rw_index.rw_index = (gamma_ramp_rw_index.rw_index & ~UINT32_C(0x7F)) |
                                             ((gamma_ramp_rw_index_pwl + 1) & 0x7F);
          WriteRegister(std::to_underlying(xenos::Register::DC_LUT_RW_INDEX),
                        std::bit_cast<u32>(new_gamma_ramp_rw_index));
        }
        if (write_gamma_ramp_component) {
          if (pipeline_enabled_) {
            pipeline_gamma_dirty_pwl_ = true;
          } else {
            OnGammaRampPWLValueWritten();
          }
        }
      } break;

      case std::to_underlying(xenos::Register::DC_LUT_30_COLOR): {
        REX_ASSERT((regs[std::to_underlying(xenos::Register::DC_LUT_RW_MODE)] & 0b1) == 0);
        auto gamma_ramp_rw_index = regs.Get<xenos::reg::DC_LUT_RW_INDEX>();
        u32 gamma_ramp_write_enable_mask =
            regs[std::to_underlying(xenos::Register::DC_LUT_WRITE_EN_MASK)] & 0b111;
        if (gamma_ramp_write_enable_mask) {
          xenos::reg::DC_LUT_30_COLOR& gamma_ramp_entry =
              gamma_ramp_256_entry_table_[gamma_ramp_rw_index.rw_index];
          auto gamma_ramp_value = regs.Get<xenos::reg::DC_LUT_30_COLOR>();
          if (gamma_ramp_write_enable_mask & 0b001) {
            gamma_ramp_entry.color_10_blue = gamma_ramp_value.color_10_blue;
          }
          if (gamma_ramp_write_enable_mask & 0b010) {
            gamma_ramp_entry.color_10_green = gamma_ramp_value.color_10_green;
          }
          if (gamma_ramp_write_enable_mask & 0b100) {
            gamma_ramp_entry.color_10_red = gamma_ramp_value.color_10_red;
          }
        }
        gamma_ramp_rw_component_ = 0;
        xenos::reg::DC_LUT_RW_INDEX new_gamma_ramp_rw_index = gamma_ramp_rw_index;
        ++new_gamma_ramp_rw_index.rw_index;
        WriteRegister(std::to_underlying(xenos::Register::DC_LUT_RW_INDEX),
                      std::bit_cast<u32>(new_gamma_ramp_rw_index));
        if (gamma_ramp_write_enable_mask) {
          if (pipeline_enabled_) {
            pipeline_gamma_dirty_256_ = true;
          } else {
            OnGammaRamp256EntryTableValueWritten();
          }
        }
      } break;

      default:
        break;
    }
  }
}

void CommandProcessor::WriteRegistersFromMem(u32 start_index, u32* base, u32 num_registers) {
  if (g_cp_fastpath_stats) {
    g_cp_stats.regs_total += num_registers;
  }
  if (pipeline_enabled_) {
    pipeline_delta_.NoteRange(start_index, num_registers);
  }
  // THP8 (a4fe91a1): split the run at every register whose write has a side effect and store the
  // rest straight into the register file. Order is preserved exactly: a side-effecting register
  // runs its WriteRegister with every earlier register of the run stored and no later one.
  if (g_cp_fastpath_bulk_regs && num_registers &&
      u64(start_index) + num_registers <= RegisterFile::kRegisterCount &&
      RegisterBitTestRange(g_register_class_bits->plain, start_index,
                           start_index + num_registers - 1)) {
    const u64* plain = g_register_class_bits->plain;
    u32* values = parse_regs_->values;
    u32 i = 0;
    while (i < num_registers) {
      u32 run = 0;
      while (i + run < num_registers && RegisterBitTest(plain, start_index + i + run)) {
        ++run;
      }
      if (run) {
        if (run >= kBulkCopyMinRun) {
          memory::copy_and_swap(values + start_index + i, base + i, run);
        } else {
          for (u32 j = 0; j < run; ++j) {
            values[start_index + i + j] = memory::load<be_u32>(base + i + j);
          }
        }
        if (g_cp_fastpath_stats) {
          g_cp_stats.regs_bulk += run;
        }
        i += run;
        continue;
      }
      WriteRegister(start_index + i, memory::load<be_u32>(base + i));
      ++i;
    }
    return;
  }
  for (u32 i = 0; i < num_registers; ++i) {
    u32 data = memory::load<be_u32>(base + i);
    WriteRegister(start_index + i, data);
  }
}

void CommandProcessor::WriteRegisterRangeFromRing(memory::RingBuffer* ring, u32 base,
                                                  u32 num_registers) {
  if (!num_registers) {
    return;
  }
  memory::RingBuffer::ReadRange range =
      ring->BeginRead(static_cast<size_t>(num_registers) * sizeof(u32));
  if (range.first_length != 0) {
    u32 first_count = static_cast<u32>(range.first_length / sizeof(u32));
    WriteRegistersFromMem(base, reinterpret_cast<u32*>(const_cast<u8*>(range.first)), first_count);
    base += first_count;
  }
  if (range.second_length != 0) {
    WriteRegistersFromMem(base, reinterpret_cast<u32*>(const_cast<u8*>(range.second)),
                          static_cast<u32>(range.second_length / sizeof(u32)));
  }
  ring->EndRead(range);
}

void CommandProcessor::WriteALURangeFromRing(memory::RingBuffer* ring, u32 base,
                                             u32 num_registers) {
  WriteRegisterRangeFromRing(ring, base + 0x4000, num_registers);
}

void CommandProcessor::WriteFetchRangeFromRing(memory::RingBuffer* ring, u32 base,
                                               u32 num_registers) {
  WriteRegisterRangeFromRing(ring, base + 0x4800, num_registers);
}

void CommandProcessor::WriteBoolRangeFromRing(memory::RingBuffer* ring, u32 base,
                                              u32 num_registers) {
  WriteRegisterRangeFromRing(ring, base + 0x4900, num_registers);
}

void CommandProcessor::WriteLoopRangeFromRing(memory::RingBuffer* ring, u32 base,
                                              u32 num_registers) {
  WriteRegisterRangeFromRing(ring, base + 0x4908, num_registers);
}

void CommandProcessor::WriteRegisterBlockRangeFromRing(memory::RingBuffer* ring, u32 base,
                                                       u32 num_registers) {
  WriteRegisterRangeFromRing(ring, base + 0x2000, num_registers);
}

void CommandProcessor::WriteALURangeFromMem(u32 start_index, u32* base, u32 num_registers) {
  WriteRegistersFromMem(start_index + 0x4000, base, num_registers);
}

void CommandProcessor::WriteFetchRangeFromMem(u32 start_index, u32* base, u32 num_registers) {
  WriteRegistersFromMem(start_index + 0x4800, base, num_registers);
}

void CommandProcessor::WriteBoolRangeFromMem(u32 start_index, u32* base, u32 num_registers) {
  WriteRegistersFromMem(start_index + 0x4900, base, num_registers);
}

void CommandProcessor::WriteLoopRangeFromMem(u32 start_index, u32* base, u32 num_registers) {
  WriteRegistersFromMem(start_index + 0x4908, base, num_registers);
}

void CommandProcessor::WriteRegisterBlockRangeFromMem(u32 start_index, u32* base,
                                                      u32 num_registers) {
  WriteRegistersFromMem(start_index + 0x2000, base, num_registers);
}

void CommandProcessor::SyncCoherency() {
  REX_PROFILE_SCOPE("gpu");

  // Volatile because this may be called from the WAIT_REG_MEM loop.
  volatile u32* regs_volatile = parse_regs_->values;
  auto status_host = std::bit_cast<xenos::reg::COHER_STATUS_HOST>(
      static_cast<u32>(regs_volatile[std::to_underlying(xenos::Register::COHER_STATUS_HOST)]));
  u32 base_host = regs_volatile[std::to_underlying(xenos::Register::COHER_BASE_HOST)];
  u32 size_host = regs_volatile[std::to_underlying(xenos::Register::COHER_SIZE_HOST)];

  if (!status_host.status) {
    return;
  }

  const char* action = "N/A";
  if (status_host.vc_action_ena && status_host.tc_action_ena) {
    action = "VC | TC";
  } else if (status_host.tc_action_ena) {
    action = "TC";
  } else if (status_host.vc_action_ena) {
    action = "VC";
  }

  REXGPU_TRACE("Make {:08X} -> {:08X} ({}b) coherent, action = {}", base_host,
               base_host + size_host, size_host, action);

  regs_volatile[std::to_underlying(xenos::Register::COHER_STATUS_HOST)] = 0;
}

void CommandProcessor::PrepareForWait() {}

void CommandProcessor::ReturnFromWait() {}

u32 CommandProcessor::ExecutePrimaryBuffer(u32 read_index, u32 write_index) {
  REX_PROFILE_SCOPE("gpu");

  // THP8 (380bead8): command processor phase attribution.
  const bool phase_timers_enabled = GetXenosSettings().cp_phase_timers.Get();
  g_cp_phase_timers_enabled = phase_timers_enabled;
  const u64 primary_start_tick = phase_timers_enabled ? Clock::GetHostTickCount() : 0;
  if (phase_timers_enabled) {
    cp_phase_timers::BeginWork(primary_start_tick);
  }

  // THP8 (a4fe91a1): parse fastpath latch, once per batch, outside the packet loop and the swap
  // tail, so the mode never changes under a half parsed packet.
  {
    const XenosSettings& settings = GetXenosSettings();
    const bool fastpath = settings.cp_fastpath.Get();
    if (fastpath && !g_register_class_bits) {
      g_register_class_bits = &BuildRegisterClassBits();
    }
    g_cp_fastpath_reg_info = fastpath && settings.cp_fastpath_reg_info.Get();
    g_cp_fastpath_bulk_regs = fastpath && settings.cp_fastpath_bulk_regs.Get();
    g_cp_fastpath_type0_constant_ranges =
        fastpath && settings.cp_fastpath_type0_constant_ranges.Get();
    g_cp_fastpath_stats = settings.cp_fastpath_stats.Get();
    g_cp_drain_census = settings.cp_drain_census.Get();
  }
  if (g_cp_fastpath_stats) {
    u64 now = Clock::GetHostTickCount();
    u64 frequency = Clock::GetHostTickFrequency();
    if (!g_cp_stats_last_tick) {
      g_cp_stats_last_tick = now;
    } else if (now - g_cp_stats_last_tick >= frequency) {
      double seconds = double(now - g_cp_stats_last_tick) / double(frequency);
      REXGPU_INFO(
          "gpu_cp_fastpath: packets/s {:.0f} (type0 {:.0f} type1 {:.0f} type3 {:.0f}) "
          "regs/s {:.0f} bulk {:.0f} ({:.1f}%) type0_seq {:.0f}/{:.0f} "
          "repeat {:.0f}/{:.0f} constant_range {:.0f}/{:.0f}",
          double(g_cp_stats.packets) / seconds, double(g_cp_stats.type0_packets) / seconds,
          double(g_cp_stats.type1_packets) / seconds, double(g_cp_stats.type3_packets) / seconds,
          double(g_cp_stats.regs_total) / seconds, double(g_cp_stats.regs_bulk) / seconds,
          g_cp_stats.regs_total
              ? 100.0 * double(g_cp_stats.regs_bulk) / double(g_cp_stats.regs_total)
              : 0.0,
          double(g_cp_stats.type0_sequential_packets) / seconds,
          double(g_cp_stats.type0_sequential_regs) / seconds,
          double(g_cp_stats.type0_repeat_packets) / seconds,
          double(g_cp_stats.type0_repeat_regs) / seconds,
          double(g_cp_stats.type0_constant_range_packets) / seconds,
          double(g_cp_stats.type0_constant_range_regs) / seconds);
      g_cp_stats = CpParseStats();
      g_cp_stats_last_tick = now;
    }
  }

  u8* primary_buffer =
      GetPhysicalForWrite(physical_memory_, primary_buffer_ptr_, primary_buffer_size_);
  if (!primary_buffer) {
    REXGPU_ERROR("primary ring buffer is outside physical memory");
    return write_index;
  }
  memory::RingBuffer reader(primary_buffer, primary_buffer_size_);
  reader.SetReadOffset(read_index * sizeof(u32));
  reader.SetWriteOffset(write_index * sizeof(u32));
  do {
    if (!ExecutePacket(&reader)) {
      REXGPU_ERROR("primary ring buffer failed to execute a packet");
      REX_ASSERT_ALWAYS();
      break;
    }
  } while (reader.GetReadCount());

  if (pipeline_enabled_) {
    // THP8 (5c9f4da3): reaches EndSubmission, the issue stage's own command buffer.
    pipeline_ring_.Reserve(cp_pipeline::kPrimaryEndWords);
    pipeline_ring_.Put(cp_pipeline::kCmdPrimaryEnd);
    pipeline_ring_.Publish();
  } else {
    OnPrimaryBufferEnd();
  }

  if (phase_timers_enabled) {
    cp_phase_timers::Add(cp_phase_timers::Phase::kPrimary,
                         Clock::GetHostTickCount() - primary_start_tick);
  }

  return write_index;
}

void CommandProcessor::ExecuteIndirectBuffer(u32 ptr, u32 count) {
  REX_PROFILE_SCOPE("gpu");

  u8* indirect_buffer = GetPhysicalForWrite(physical_memory_, ptr, count * sizeof(u32));
  if (!indirect_buffer) {
    REXGPU_ERROR("indirect buffer is outside physical memory");
    return;
  }
  memory::RingBuffer reader(indirect_buffer, count * sizeof(u32));
  reader.SetWriteOffset(count * sizeof(u32));
  do {
    if (!ExecutePacket(&reader)) {
      REXGPU_ERROR("indirect buffer failed to execute a packet");
      REX_ASSERT_ALWAYS();
      break;
    }
  } while (reader.GetReadCount());
}

void CommandProcessor::ExecutePacket(u32 ptr, u32 count) {
  u8* packet_buffer = GetPhysicalForWrite(physical_memory_, ptr, count * sizeof(u32));
  if (!packet_buffer) {
    REXGPU_ERROR("ExecutePacket buffer is outside physical memory");
    return;
  }
  memory::RingBuffer reader(packet_buffer, count * sizeof(u32));
  reader.SetWriteOffset(count * sizeof(u32));
  do {
    if (!ExecutePacket(&reader)) {
      REXGPU_ERROR("ExecutePacket failed to execute a packet");
      REX_ASSERT_ALWAYS();
      break;
    }
  } while (reader.GetReadCount());
}

bool CommandProcessor::ExecutePacket(memory::RingBuffer* reader) {
  const u32 packet = reader->ReadAndSwap<u32>();
  const u32 packet_type = packet >> 30;
  if (g_cp_fastpath_stats) {
    ++g_cp_stats.packets;
  }
  if (packet == 0) {
    return true;
  }

  if (packet == 0xCDCDCDCD) {
    REXGPU_WARN("GPU packet is CDCDCDCD, which probably means uninitialized memory was read");
  }

  switch (packet_type) {
    case 0x00:
      if (g_cp_fastpath_stats) {
        ++g_cp_stats.type0_packets;
      }
      return ExecutePacketType0(reader, packet);
    case 0x01:
      if (g_cp_fastpath_stats) {
        ++g_cp_stats.type1_packets;
      }
      return ExecutePacketType1(reader, packet);
    case 0x02:
      return ExecutePacketType2(reader, packet);
    case 0x03:
      if (g_cp_fastpath_stats) {
        ++g_cp_stats.type3_packets;
      }
      return ExecutePacketType3(reader, packet);
    default:
      REX_UNHANDLED_CASE(packet_type);
      return false;
  }
}

bool CommandProcessor::ExecutePacketType0(memory::RingBuffer* reader, u32 packet) {
  u32 count = ((packet >> 16) & 0x3FFF) + 1;
  if (reader->GetReadCount() < count * sizeof(u32)) {
    REXGPU_FAIL(false, "ExecutePacketType0 overflow (read count {:08X}, packet count {:08X})",
                reader->GetReadCount(), count * sizeof(u32));
  }

  u32 base_index = (packet & 0x7FFF);
  u32 write_one_reg = (packet >> 15) & 0x1;
  if (g_cp_fastpath_stats) {
    if (write_one_reg) {
      ++g_cp_stats.type0_repeat_packets;
      g_cp_stats.type0_repeat_regs += count;
    } else if (count > 1) {
      ++g_cp_stats.type0_sequential_packets;
      g_cp_stats.type0_sequential_regs += count;
      if (IsShaderConstantRange(base_index, base_index + count - 1)) {
        ++g_cp_stats.type0_constant_range_packets;
        g_cp_stats.type0_constant_range_regs += count;
      }
    }
  }
  // THP8 (a4fe91a1): only a sequential run can be written in bulk; a write_one_reg packet rewrites
  // one register and each write keeps its side effects in order. Constant-only ranges go through
  // the backend range writer, which coalesces the invalidation work; other profitable runs use
  // the base range writer non-virtually, which still routes side-effecting registers through the
  // virtual WriteRegister.
  if (g_cp_fastpath_type0_constant_ranges && !write_one_reg && count > 1 &&
      u64(base_index) + count <= RegisterFile::kRegisterCount &&
      IsShaderConstantRange(base_index, base_index + count - 1)) {
    if (g_cp_fastpath_stats) {
      g_cp_stats.regs_total += count;
    }
    WriteRegisterRangeFromRing(reader, base_index, count);
  } else if (g_cp_fastpath_bulk_regs && !write_one_reg && count > 1 &&
             u64(base_index) + count <= RegisterFile::kRegisterCount &&
             RegisterBitTestRange(g_register_class_bits->plain, base_index,
                                  base_index + count - 1)) {
    memory::RingBuffer::ReadRange range = reader->BeginRead(size_t(count) * sizeof(u32));
    u32 written = 0;
    if (range.first_length != 0) {
      written = u32(range.first_length / sizeof(u32));
      CommandProcessor::WriteRegistersFromMem(
          base_index, reinterpret_cast<u32*>(const_cast<u8*>(range.first)), written);
    }
    if (range.second_length != 0) {
      CommandProcessor::WriteRegistersFromMem(
          base_index + written, reinterpret_cast<u32*>(const_cast<u8*>(range.second)),
          u32(range.second_length / sizeof(u32)));
    }
    reader->EndRead(range);
  } else {
    if (g_cp_fastpath_stats) {
      g_cp_stats.regs_total += count;
    }
    for (u32 m = 0; m < count; m++) {
      u32 reg_data = reader->ReadAndSwap<u32>();
      u32 target_index = write_one_reg ? base_index : base_index + m;
      WriteRegister(target_index, reg_data);
    }
  }

  return true;
}

bool CommandProcessor::ExecutePacketType1(memory::RingBuffer* reader, u32 packet) {
  u32 reg_index_1 = packet & 0x7FF;
  u32 reg_index_2 = (packet >> 11) & 0x7FF;
  u32 reg_data_1 = reader->ReadAndSwap<u32>();
  u32 reg_data_2 = reader->ReadAndSwap<u32>();
  WriteRegister(reg_index_1, reg_data_1);
  WriteRegister(reg_index_2, reg_data_2);
  if (g_cp_fastpath_stats) {
    g_cp_stats.regs_total += 2;
  }
  return true;
}

bool CommandProcessor::ExecutePacketType2([[maybe_unused]] memory::RingBuffer* reader,
                                          [[maybe_unused]] u32 packet) {
  return true;
}

bool CommandProcessor::ExecutePacketType3(memory::RingBuffer* reader, u32 packet) {
  u32 opcode = (packet >> 8) & 0x7F;
  u32 count = ((packet >> 16) & 0x3FFF) + 1;
  auto data_start_offset = reader->GetReadOffset();

  if (reader->GetReadCount() < count * sizeof(u32)) {
    REXGPU_FAIL(false, "ExecutePacketType3 overflow (read count {:08X}, packet count {:08X})",
                reader->GetReadCount(), count * sizeof(u32));
  }

  if (packet & 1) {
    bool any_pass = (bin_select_ & bin_mask_) != 0;
    if (!any_pass || opcode == PM4_XE_SWAP) {
      reader->AdvanceRead(count * sizeof(u32));
      return true;
    }
  }

  bool result = false;
  switch (opcode) {
    case PM4_ME_INIT:
      result = ExecutePacketType3_ME_INIT(reader, packet, count);
      break;
    case PM4_NOP:
      result = ExecutePacketType3_NOP(reader, packet, count);
      break;
    case PM4_INTERRUPT:
      DrainCensusNoteDrain();
      PipelineDrain(kDrainInterrupt);
      result = ExecutePacketType3_INTERRUPT(reader, packet, count);
      break;
    case PM4_XE_SWAP:
      result = ExecutePacketType3_XE_SWAP(reader, packet, count);
      break;
    case PM4_INDIRECT_BUFFER:
    case PM4_INDIRECT_BUFFER_PFD:
      result = ExecutePacketType3_INDIRECT_BUFFER(reader, packet, count);
      break;
    case PM4_WAIT_REG_MEM:
      result = ExecutePacketType3_WAIT_REG_MEM(reader, packet, count);
      break;
    case PM4_REG_RMW:
      result = ExecutePacketType3_REG_RMW(reader, packet, count);
      break;
    case PM4_REG_TO_MEM:
      DrainCensusNoteDrain();
      PipelineDrain(kDrainRegToMem);
      result = ExecutePacketType3_REG_TO_MEM(reader, packet, count);
      break;
    case PM4_MEM_WRITE:
      DrainCensusNoteDrain();
      PipelineDrain(kDrainMemWrite);
      result = ExecutePacketType3_MEM_WRITE(reader, packet, count);
      break;
    case PM4_COND_WRITE:
      DrainCensusNoteDrain();
      PipelineDrain(kDrainCondWrite);
      result = ExecutePacketType3_COND_WRITE(reader, packet, count);
      break;
    case PM4_EVENT_WRITE:
      DrainCensusNoteDrain();
      // No pipeline drain: this handler writes VGT_EVENT_INITIATOR and nothing else.
      result = ExecutePacketType3_EVENT_WRITE(reader, packet, count);
      break;
    case PM4_EVENT_WRITE_SHD:
      DrainCensusNoteDrain();
      // No pipeline drain: its one guest visible store is ordered through the stream.
      result = ExecutePacketType3_EVENT_WRITE_SHD(reader, packet, count);
      break;
    case PM4_EVENT_WRITE_EXT:
      DrainCensusNoteDrain();
      PipelineDrain(kDrainEventWriteExt);
      result = ExecutePacketType3_EVENT_WRITE_EXT(reader, packet, count);
      break;
    case PM4_EVENT_WRITE_ZPD:
      DrainCensusNoteDrain();
      PipelineDrain(kDrainEventWriteZpd);
      result = ExecutePacketType3_EVENT_WRITE_ZPD(reader, packet, count);
      break;
    case PM4_DRAW_INDX:
      result = ExecutePacketType3_DRAW_INDX(reader, packet, count);
      break;
    case PM4_DRAW_INDX_2:
      result = ExecutePacketType3_DRAW_INDX_2(reader, packet, count);
      break;
    case PM4_SET_CONSTANT:
      result = ExecutePacketType3_SET_CONSTANT(reader, packet, count);
      break;
    case PM4_SET_CONSTANT2:
      result = ExecutePacketType3_SET_CONSTANT2(reader, packet, count);
      break;
    case PM4_LOAD_ALU_CONSTANT:
      result = ExecutePacketType3_LOAD_ALU_CONSTANT(reader, packet, count);
      break;
    case PM4_SET_SHADER_CONSTANTS:
      result = ExecutePacketType3_SET_SHADER_CONSTANTS(reader, packet, count);
      break;
    case PM4_IM_LOAD:
      DrainCensusNoteDrain(kDrainShader);
      result = ExecutePacketType3_IM_LOAD(reader, packet, count);
      break;
    case PM4_IM_LOAD_IMMEDIATE:
      DrainCensusNoteDrain(kDrainShader);
      result = ExecutePacketType3_IM_LOAD_IMMEDIATE(reader, packet, count);
      break;
    case PM4_INVALIDATE_STATE:
      result = ExecutePacketType3_INVALIDATE_STATE(reader, packet, count);
      break;
    case PM4_VIZ_QUERY:
      DrainCensusNoteDrain();
      PipelineDrain(kDrainVizQuery);
      result = ExecutePacketType3_VIZ_QUERY(reader, packet, count);
      break;

    case PM4_SET_BIN_MASK_LO: {
      u32 value = reader->ReadAndSwap<u32>();
      bin_mask_ = (bin_mask_ & 0xFFFFFFFF00000000ull) | value;
      result = true;
    } break;
    case PM4_SET_BIN_MASK_HI: {
      u32 value = reader->ReadAndSwap<u32>();
      bin_mask_ = (bin_mask_ & 0xFFFFFFFFull) | (static_cast<u64>(value) << 32);
      result = true;
    } break;
    case PM4_SET_BIN_SELECT_LO: {
      u32 value = reader->ReadAndSwap<u32>();
      bin_select_ = (bin_select_ & 0xFFFFFFFF00000000ull) | value;
      result = true;
    } break;
    case PM4_SET_BIN_SELECT_HI: {
      u32 value = reader->ReadAndSwap<u32>();
      bin_select_ = (bin_select_ & 0xFFFFFFFFull) | (static_cast<u64>(value) << 32);
      result = true;
    } break;
    case PM4_SET_BIN_MASK: {
      REX_ASSERT(count == 2);
      u64 val_hi = reader->ReadAndSwap<u32>();
      u64 val_lo = reader->ReadAndSwap<u32>();
      bin_mask_ = (val_hi << 32) | val_lo;
      result = true;
    } break;
    case PM4_SET_BIN_SELECT: {
      REX_ASSERT(count == 2);
      u64 val_hi = reader->ReadAndSwap<u32>();
      u64 val_lo = reader->ReadAndSwap<u32>();
      bin_select_ = (val_hi << 32) | val_lo;
      result = true;
    } break;
    case PM4_CONTEXT_UPDATE: {
      REX_ASSERT(count == 1);
      u32 value = reader->ReadAndSwap<u32>();
      REXGPU_TRACE("GPU context update = {:08X}", value);
      REX_ASSERT(value == 0);
      result = true;
      break;
    }
    case PM4_WAIT_FOR_IDLE: {
      REX_ASSERT(count == 1);
      u32 value = reader->ReadAndSwap<u32>();
      REXGPU_TRACE("GPU wait for idle = {:08X}", value);
      result = true;
      break;
    }

    default:
      REXGPU_DEV("Unimplemented GPU opcode 0x{:02X} with count {}\n", opcode, count);
      REX_ASSERT_ALWAYS();
      reader->AdvanceRead(count * sizeof(u32));
      break;
  }

  REX_ASSERT(reader->GetReadOffset() ==
             (data_start_offset + (count * sizeof(u32))) % reader->GetCapacity());
  return result;
}

bool CommandProcessor::ExecutePacketType3_ME_INIT(memory::RingBuffer* reader,
                                                  [[maybe_unused]] u32 packet, u32 count) {
  me_bin_.clear();
  for (u32 i = 0; i < count; i++) {
    me_bin_.push_back(reader->ReadAndSwap<u32>());
  }

  return true;
}

bool CommandProcessor::ExecutePacketType3_NOP(memory::RingBuffer* reader,
                                              [[maybe_unused]] u32 packet, u32 count) {
  reader->AdvanceRead(count * sizeof(u32));
  return true;
}

bool CommandProcessor::ExecutePacketType3_INTERRUPT(memory::RingBuffer* reader,
                                                    [[maybe_unused]] u32 packet,
                                                    [[maybe_unused]] u32 count) {
  REX_PROFILE_SCOPE("gpu");

  u32 cpu_mask = reader->ReadAndSwap<u32>();
  for (int n = 0; n < 6; n++) {
    if (cpu_mask & (1 << n)) {
      if (graphics_system_) {
        graphics_system_->DispatchInterruptCallback(1, n);
      }
    }
  }
  return true;
}

bool CommandProcessor::ExecutePacketType3_XE_SWAP(memory::RingBuffer* reader,
                                                  [[maybe_unused]] u32 packet, u32 count) {
  REX_PROFILE_SCOPE("gpu");

  // THP8 (5c9f4da3): every draw of the frame runs before its counters are snapshotted.
  PipelineDrain(kDrainFrameEnd);
  PipelineReportFrame();

  const u64 swap_packet_tick = rex::Clock::GetHostTickCount();  // THP8 (380bead8)

#ifdef REXGLUE_ENABLE_PERF_COUNTERS
  {
    static u64 last_frame_tick = 0;
    u64 now = rex::Clock::GetHostTickCount();
    if (last_frame_tick) {
      u64 freq = rex::Clock::GetHostTickFrequency();
      i64 dt_us = static_cast<i64>((now - last_frame_tick) * 1000000 / freq);
      REX_PERF_SET("frame_time_us", dt_us);
      REX_PERF_SET("fps", freq / (now - last_frame_tick));
    }
    last_frame_tick = now;
  }
  // THP8 (0061): publish command-processor-owned deferred counters before the frame snapshot, one
  // add per nonzero counter instead of thousands of per-draw atomics.
  rex::platform::FlushDeferredCounters();
#endif
  // THP8 (380bead8): the frame's phase attribution lands beside its draws.
  cp_phase_timers::PublishBeforeFlip(swap_packet_tick, GetXenosSettings().cp_phase_timers.Get());
  rex::platform::Profiler::EndFrame();

  u32 magic = reader->ReadAndSwap<memory::FourCCT>();
  REX_ASSERT(magic == kSwapSignature);

  u32 frontbuffer_ptr = reader->ReadAndSwap<u32>();
  u32 frontbuffer_width = reader->ReadAndSwap<u32>();
  u32 frontbuffer_height = reader->ReadAndSwap<u32>();
  reader->AdvanceRead((count - 4) * sizeof(u32));

  DrainCensusNoteDrain(kDrainSwap);
  DrainCensusReport();
  if (pipeline_enabled_) {
    // THP8 (5c9f4da3): presentation is issue stage work, ordered through the stream; the parse
    // stage waits for it where it used to wait for IssueSwap itself.
    u64 issue_swap_tick = Clock::GetHostTickCount();
    pipeline_ring_.Reserve(cp_pipeline::kSwapWords);
    pipeline_ring_.Put(cp_pipeline::kCmdSwap);
    pipeline_ring_.Put(frontbuffer_ptr);
    pipeline_ring_.Put(frontbuffer_width);
    pipeline_ring_.Put(frontbuffer_height);
    pipeline_ring_.Publish();
    const bool phase_timers = GetXenosSettings().cp_phase_timers.Get();
    if (pipeline_swap_drain_ || phase_timers) {
      PipelineDrain(kDrainSwapCmd);
      if (phase_timers) {
        cp_phase_timers::Add(cp_phase_timers::Phase::kSwap,
                             Clock::GetHostTickCount() - issue_swap_tick);
      }
    }
  } else if (GetXenosSettings().cp_phase_timers.Get()) {
    u64 issue_swap_tick = Clock::GetHostTickCount();
    IssueSwap(frontbuffer_ptr, frontbuffer_width, frontbuffer_height);
    cp_phase_timers::Add(cp_phase_timers::Phase::kSwap, Clock::GetHostTickCount() - issue_swap_tick);
  } else {
    IssueSwap(frontbuffer_ptr, frontbuffer_width, frontbuffer_height);
  }
  if (graphics_system_) {
    graphics_system_->NotifySwap();
  }

  // THP8 (a4fe91a1): native residency telemetry, after the swap so the guest visible swap tail
  // keeps its shape. The frame's counters were snapshotted above, so the drain set here lands in
  // the next CSV row.
  if (GetXenosSettings().native_stats.Get()) {
    i64 drain_us = -1;
    if (g_last_draw_tick) {
      u64 now = Clock::GetHostTickCount();
      u64 frequency = Clock::GetHostTickFrequency();
      drain_us = static_cast<i64>((now - g_last_draw_tick) * 1000000 / frequency);
      REX_PERF_SET("cp_drain_us", drain_us);
      g_last_draw_tick = 0;
    }
    native_telemetry::EndFrame(drain_us);
  }

  ++counter_;
  return true;
}

bool CommandProcessor::ExecutePacketType3_INDIRECT_BUFFER(memory::RingBuffer* reader,
                                                          [[maybe_unused]] u32 packet,
                                                          [[maybe_unused]] u32 count) {
  u32 list_ptr = CPUToGPU(reader->ReadAndSwap<u32>());
  u32 list_length = reader->ReadAndSwap<u32>();
  REX_ASSERT((list_length & ~0xFFFFF) == 0);
  list_length &= 0xFFFFF;
  ExecuteIndirectBuffer(GPUToCPU(list_ptr), list_length);
  return true;
}

bool CommandProcessor::ExecutePacketType3_WAIT_REG_MEM(memory::RingBuffer* reader,
                                                       [[maybe_unused]] u32 packet,
                                                       [[maybe_unused]] u32 count) {
  REX_PROFILE_SCOPE("gpu");

  u32 wait_info = reader->ReadAndSwap<u32>();
  u32 poll_reg_addr = reader->ReadAndSwap<u32>();
  u32 ref = reader->ReadAndSwap<u32>();
  u32 mask = reader->ReadAndSwap<u32>();
  u32 wait = reader->ReadAndSwap<u32>();

  bool is_memory = (wait_info & 0x10) != 0;

  bool matched = false;
  bool drained_for_wait = false;  // THP8 (5c9f4da3)
  u32 attempts = 0;
  const auto back_off = [&attempts] {
    constexpr u32 kYields = 16;
    constexpr u32 kLongestSleepMicroseconds = 1000;
    if (attempts < kYields) {
      rex::platform::MaybeYield();
    } else {
      const u32 doublings = std::min<u32>(attempts - kYields, 5);
      rex::platform::SleepFor(
          std::chrono::microseconds(std::min<u32>(kLongestSleepMicroseconds, 50u << doublings)));
    }
    ++attempts;
  };
  do {
    u32 value = 0;
    if (is_memory) {
      value = LoadAcquire(physical_memory_, poll_reg_addr & ~static_cast<u32>(0x3));
      value = xenos::GPUSwap(value, static_cast<xenos::Endian>(poll_reg_addr & 0x3));
    } else {
      value = ReadRegisterValue(poll_reg_addr);
      if (poll_reg_addr == std::to_underlying(xenos::Register::COHER_STATUS_HOST)) {
        SyncCoherency();
        value = ReadRegisterValue(poll_reg_addr);
      }
    }
    const u32 wait_function = wait_info & 0x7;
    switch (wait_function) {
      case 0x0:
        matched = false;
        break;
      case 0x1:
        matched = (value & mask) < ref;
        break;
      case 0x2:
        matched = (value & mask) <= ref;
        break;
      case 0x3:
        matched = (value & mask) == ref;
        break;
      case 0x4:
        matched = (value & mask) != ref;
        break;
      case 0x5:
        matched = (value & mask) >= ref;
        break;
      case 0x6:
        matched = (value & mask) > ref;
        break;
      case 0x7:
        matched = true;
        break;
      default:
        REX_UNHANDLED_CASE(wait_function);
        break;
    }
    if (!matched && pipeline_enabled_ && !drained_for_wait) {
      // THP8 (5c9f4da3): the value may be a scratch writeback or memory write still in the issue
      // stream. Drain once and test again before treating this as a wait on the guest CPU; the
      // common already satisfied case stays free.
      drained_for_wait = true;
      ++pipeline_wait_drains_;
      PipelineDrain(kDrainWaitRegMem);
      continue;
    }
    if (!matched) {
      ++pipeline_wait_polls_;
      if (wait >= 0x100) {
        PrepareForWait();
        if (!graphics_system_->IsVSyncEnabled()) {
          back_off();
        } else {
          // THP8 (a4fe91a1): the poll interval is a whole millisecond hint on the thread that
          // produces every draw; honoring it literally spends 1 ms of a 16.67 ms frame per wait
          // and quantized this title from 60 to 30 Hz. Cap it well under a frame; the recheck
          // loop costs almost nothing per iteration.
          constexpr auto kMaxPollWait = std::chrono::microseconds(125);
          auto requested = std::chrono::duration_cast<std::chrono::microseconds>(
              std::chrono::milliseconds(wait / 0x100));
          rex::platform::SleepFor(std::min(requested, kMaxPollWait));
        }
        rex::platform::SyncMemory();
        ReturnFromWait();

        if (!worker_running_) {
          return false;
        }
      } else {
        back_off();
        if (!worker_running_) {
          return false;
        }
      }
    }
  } while (!matched);

  return true;
}

bool CommandProcessor::ExecutePacketType3_REG_RMW(memory::RingBuffer* reader,
                                                  [[maybe_unused]] u32 packet,
                                                  [[maybe_unused]] u32 count) {
  u32 rmw_info = reader->ReadAndSwap<u32>();
  u32 and_mask = reader->ReadAndSwap<u32>();
  u32 or_mask = reader->ReadAndSwap<u32>();
  u32 value = parse_regs_->values[rmw_info & 0x1FFF];
  if ((rmw_info >> 31) & 0x1) {
    value &= parse_regs_->values[and_mask & 0x1FFF];
  } else {
    value &= and_mask;
  }
  if ((rmw_info >> 30) & 0x1) {
    value |= parse_regs_->values[or_mask & 0x1FFF];
  } else {
    value |= or_mask;
  }
  WriteRegister(rmw_info & 0x1FFF, value);
  return true;
}

bool CommandProcessor::ExecutePacketType3_REG_TO_MEM(memory::RingBuffer* reader,
                                                     [[maybe_unused]] u32 packet,
                                                     [[maybe_unused]] u32 count) {
  u32 reg_addr = reader->ReadAndSwap<u32>();
  u32 mem_addr = reader->ReadAndSwap<u32>();

  u32 reg_val = ReadRegisterValue(reg_addr);

  auto endianness = static_cast<xenos::Endian>(mem_addr & 0x3);
  mem_addr &= ~0x3;
  reg_val = GPUSwap(reg_val, endianness);
  StoreRelease(physical_memory_, mem_addr, reg_val);

  return true;
}

bool CommandProcessor::ExecutePacketType3_MEM_WRITE(memory::RingBuffer* reader,
                                                    [[maybe_unused]] u32 packet, u32 count) {
  u32 write_addr = reader->ReadAndSwap<u32>();
  for (u32 i = 0; i < count - 1; i++) {
    u32 write_data = reader->ReadAndSwap<u32>();

    auto endianness = static_cast<xenos::Endian>(write_addr & 0x3);
    auto addr = write_addr & ~0x3;
    write_data = GPUSwap(write_data, endianness);
    StoreRelease(physical_memory_, addr, write_data);
    write_addr += 4;
  }

  return true;
}

bool CommandProcessor::ExecutePacketType3_COND_WRITE(memory::RingBuffer* reader,
                                                     [[maybe_unused]] u32 packet,
                                                     [[maybe_unused]] u32 count) {
  u32 wait_info = reader->ReadAndSwap<u32>();
  u32 poll_reg_addr = reader->ReadAndSwap<u32>();
  u32 ref = reader->ReadAndSwap<u32>();
  u32 mask = reader->ReadAndSwap<u32>();
  u32 write_reg_addr = reader->ReadAndSwap<u32>();
  u32 write_data = reader->ReadAndSwap<u32>();
  u32 value;
  if (wait_info & 0x10) {
    auto endianness = static_cast<xenos::Endian>(poll_reg_addr & 0x3);
    poll_reg_addr &= ~0x3;
    value = LoadAcquire(physical_memory_, poll_reg_addr);
    value = GPUSwap(value, endianness);
  } else {
    value = ReadRegisterValue(poll_reg_addr);
  }
  bool matched = false;
  const u32 wait_function = wait_info & 0x7;
  switch (wait_function) {
    case 0x0:
      matched = false;
      break;
    case 0x1:
      matched = (value & mask) < ref;
      break;
    case 0x2:
      matched = (value & mask) <= ref;
      break;
    case 0x3:
      matched = (value & mask) == ref;
      break;
    case 0x4:
      matched = (value & mask) != ref;
      break;
    case 0x5:
      matched = (value & mask) >= ref;
      break;
    case 0x6:
      matched = (value & mask) > ref;
      break;
    case 0x7:
      matched = true;
      break;
    default:
      REX_UNHANDLED_CASE(wait_function);
      break;
  }
  if (matched) {
    if (wait_info & 0x100) {
      auto endianness = static_cast<xenos::Endian>(write_reg_addr & 0x3);
      write_reg_addr &= ~0x3;
      write_data = GPUSwap(write_data, endianness);
      StoreRelease(physical_memory_, write_reg_addr, write_data);
    } else {
      WriteRegister(write_reg_addr, write_data);
    }
  }
  return true;
}

bool CommandProcessor::ExecutePacketType3_EVENT_WRITE(memory::RingBuffer* reader,
                                                      [[maybe_unused]] u32 packet, u32 count) {
  u32 initiator = reader->ReadAndSwap<u32>();
  WriteRegister(std::to_underlying(xenos::Register::VGT_EVENT_INITIATOR), initiator & 0x3F);
  if (count == 1) {
  } else {
    REX_ASSERT_ALWAYS();
    reader->AdvanceRead((count - 1) * sizeof(u32));
  }
  return true;
}

bool CommandProcessor::ExecutePacketType3_EVENT_WRITE_SHD(memory::RingBuffer* reader,
                                                          [[maybe_unused]] u32 packet,
                                                          [[maybe_unused]] u32 count) {
  u32 initiator = reader->ReadAndSwap<u32>();
  u32 address = reader->ReadAndSwap<u32>();
  u32 value = reader->ReadAndSwap<u32>();

  WriteRegister(std::to_underlying(xenos::Register::VGT_EVENT_INITIATOR), initiator & 0x3F);
  u32 data_value;
  if ((initiator >> 31) & 0x1) {
    data_value = counter_;
  } else {
    data_value = value;
  }
  auto endianness = static_cast<xenos::Endian>(address & 0x3);
  address &= ~0x3;
  data_value = GPUSwap(data_value, endianness);
  if (pipeline_enabled_) {
    // THP8 (5c9f4da3): how the guest learns the work in front of it finished, so it must not
    // become visible before that work ran.
    pipeline_ring_.Reserve(cp_pipeline::kMemStoreWords);
    pipeline_ring_.Put(cp_pipeline::kCmdMemStore);
    pipeline_ring_.Put(address);
    pipeline_ring_.Put(data_value);
    pipeline_ring_.Publish();
    return true;
  }
  StoreRelease(physical_memory_, address, data_value);
  return true;
}

bool CommandProcessor::ExecutePacketType3_EVENT_WRITE_EXT(memory::RingBuffer* reader,
                                                          [[maybe_unused]] u32 packet,
                                                          [[maybe_unused]] u32 count) {
  u32 initiator = reader->ReadAndSwap<u32>();
  u32 address = reader->ReadAndSwap<u32>();
  WriteRegister(std::to_underlying(xenos::Register::VGT_EVENT_INITIATOR), initiator & 0x3F);
  auto endianness = static_cast<xenos::Endian>(address & 0x3);
  address &= ~0x3;

  u16 extents[] = {
      0 >> 3,                                    // min x
      xenos::kTexture2DCubeMaxWidthHeight >> 3,  // max x
      0 >> 3,                                    // min y
      xenos::kTexture2DCubeMaxWidthHeight >> 3,  // max y
      0,                                         // min z
      1,                                         // max z
  };
  REX_ASSERT(endianness == xenos::Endian::k8in16);
  u8* extents_destination = GetPhysicalForWrite(physical_memory_, address, sizeof(extents));
  if (!extents_destination) {
    return true;
  }
  memory::copy_and_swap_16_unaligned(extents_destination, extents, rex::CountOf(extents));
  return true;
}

void CommandProcessor::WriteSampleCounts(xenos::DepthSampleCounts& counts, u32 samples) {
  counts.Total_A = samples;
  counts.Total_B = 0;
  counts.StencilFail_A = 0;
  counts.StencilFail_B = 0;
  counts.ZFail_B.Store(0, std::memory_order_release);
  counts.ZFail_A.Store(0, std::memory_order_release);
  counts.ZPass_B.Store(0, std::memory_order_release);
  counts.ZPass_A.Store(samples, std::memory_order_release);
}

bool CommandProcessor::ExecutePacketType3_EVENT_WRITE_ZPD(memory::RingBuffer* reader,
                                                          [[maybe_unused]] u32 packet, u32 count) {
  REX_ASSERT(count == 1);
  u32 initiator = reader->ReadAndSwap<u32>();
  WriteRegister(std::to_underlying(xenos::Register::VGT_EVENT_INITIATOR), initiator & 0x3F);

  auto fake_sample_count = GetXenosSettings().query_occlusion_fake_sample_count.Get();
  if (fake_sample_count >= 0) {
    auto* sample_counts = GetPhysicalForWrite<DepthSampleCounts>(
        physical_memory_,
        parse_regs_->values[std::to_underlying(xenos::Register::RB_SAMPLE_COUNT_ADDR)],
        sizeof(DepthSampleCounts));
    if (!sample_counts) {
      return true;
    }
    // D3D writes 0xFFFFFEED to these locations only on D3DISSUE_END to mark a finished query.
    bool is_end_via_z_pass =
        sample_counts->ZPass_A == kQueryFinished || sample_counts->ZPass_B == kQueryFinished;
    // Older D3D versions check ZFail.
    bool is_end_via_z_fail =
        sample_counts->ZFail_A == kQueryFinished || sample_counts->ZFail_B == kQueryFinished;
    WriteSampleCounts(*sample_counts, is_end_via_z_pass || is_end_via_z_fail
                                          ? static_cast<u32>(fake_sample_count)
                                          : 0);
  }

  return true;
}

bool CommandProcessor::ExecutePacketType3Draw(memory::RingBuffer* reader,
                                              [[maybe_unused]] u32 packet, const char* opcode_name,
                                              [[maybe_unused]] u32 viz_query_condition,
                                              u32 count_remaining) {
  REX_ASSERT(count_remaining != 0);
  if (!count_remaining) {
    REXGPU_FAIL(false, "{} packet is too small to read VGT_DRAW_INITIATOR", opcode_name);
  }
  xenos::reg::VGT_DRAW_INITIATOR vgt_draw_initiator;
  vgt_draw_initiator.value = reader->ReadAndSwap<u32>();
  --count_remaining;
  WriteRegister(std::to_underlying(xenos::Register::VGT_DRAW_INITIATOR), vgt_draw_initiator.value);

  bool draw_succeeded = true;
  bool is_indexed = false;
  IndexBuffer index_buffer_info;
  switch (vgt_draw_initiator.source_select) {
    case xenos::SourceSelect::kDMA: {
      is_indexed = true;

      // Check bounds separately so a single missing value skips 1 word, not 2.
      REX_ASSERT(count_remaining != 0);
      if (!count_remaining) {
        REXGPU_FAIL(false, "{} packet is too small to read VGT_DMA_BASE", opcode_name);
      }
      u32 vgt_dma_base = reader->ReadAndSwap<u32>();
      --count_remaining;
      WriteRegister(std::to_underlying(xenos::Register::VGT_DMA_BASE), vgt_dma_base);
      xenos::reg::VGT_DMA_SIZE vgt_dma_size;
      REX_ASSERT(count_remaining != 0);
      if (!count_remaining) {
        REXGPU_FAIL(false, "{} packet is too small to read VGT_DMA_SIZE", opcode_name);
      }
      vgt_dma_size.value = reader->ReadAndSwap<u32>();
      --count_remaining;
      WriteRegister(std::to_underlying(xenos::Register::VGT_DMA_SIZE), vgt_dma_size.value);

      u32 index_size_bytes =
          vgt_draw_initiator.index_size == xenos::IndexFormat::kInt16 ? sizeof(u16) : sizeof(u32);
      index_buffer_info.guest_base = vgt_dma_base & ~(index_size_bytes - 1);
      index_buffer_info.endianness = vgt_dma_size.swap_mode;
      index_buffer_info.format = vgt_draw_initiator.index_size;
      index_buffer_info.length = static_cast<size_t>(vgt_dma_size.num_words) * index_size_bytes;
      index_buffer_info.count = vgt_draw_initiator.num_indices;
    } break;
    case xenos::SourceSelect::kImmediate: {
      REXGPU_ERROR(
          "{}: Using immediate vertex indices, which are not supported yet. "
          "Report the title to ReXGlue developers!",
          opcode_name, static_cast<u32>(vgt_draw_initiator.source_select));
      draw_succeeded = false;
      REX_ASSERT_ALWAYS();
    } break;
    case xenos::SourceSelect::kAutoIndex: {
      index_buffer_info.guest_base = 0;
      index_buffer_info.length = 0;
    } break;
    default: {
      draw_succeeded = false;
      REX_UNHANDLED_CASE(vgt_draw_initiator.source_select);
    } break;
  }

  reader->AdvanceRead(count_remaining * sizeof(u32));

  if (draw_succeeded) {
    auto viz_query = parse_regs_->Get<xenos::reg::PA_SC_VIZ_QUERY>();
    if (!(viz_query.viz_query_ena && viz_query.kill_pix_post_hi_z)) {
      bool major_mode_explicit =
          xenos::IsMajorModeExplicit(vgt_draw_initiator.major_mode, vgt_draw_initiator.prim_type);
      DrainCensusNoteDraw();
      if (pipeline_enabled_) {
        // THP8 (5c9f4da3): the register delta, then the draw. Publishing is a store unless the
        // consumer parked; the batch mostly sets how long the issue stage waits after a drain.
        PipelineFlushRegs();
        pipeline_ring_.Reserve(cp_pipeline::kDrawWords);
        pipeline_ring_.Put(cp_pipeline::kCmdDraw);
        pipeline_ring_.Put(static_cast<u32>(vgt_draw_initiator.prim_type));
        pipeline_ring_.Put(vgt_draw_initiator.num_indices);
        pipeline_ring_.Put((is_indexed ? 1u : 0u) | (major_mode_explicit ? 2u : 0u));
        pipeline_ring_.Put(static_cast<u32>(index_buffer_info.format));
        pipeline_ring_.Put(static_cast<u32>(index_buffer_info.endianness));
        pipeline_ring_.Put(index_buffer_info.count);
        pipeline_ring_.Put(index_buffer_info.guest_base);
        pipeline_ring_.Put(static_cast<u32>(index_buffer_info.length));
        for (u32 i = 0; i < 6; ++i) {
          pipeline_ring_.Put(0);  // draw marker and viz query condition, not produced yet
        }
        ++pipeline_draws_;
        if (++pipeline_batch_draws_ >= pipeline_batch_) {
          pipeline_batch_draws_ = 0;
          pipeline_ring_.Publish();
        }
      } else if (g_cp_phase_timers_enabled) {
        u64 issue_draw_tick = Clock::GetHostTickCount();
        draw_succeeded = IssueDraw(vgt_draw_initiator.prim_type, vgt_draw_initiator.num_indices,
                                   is_indexed ? &index_buffer_info : nullptr, major_mode_explicit);
        cp_phase_timers::Add(cp_phase_timers::Phase::kIssueDraw,
                             Clock::GetHostTickCount() - issue_draw_tick);
      } else {
        draw_succeeded = IssueDraw(vgt_draw_initiator.prim_type, vgt_draw_initiator.num_indices,
                                   is_indexed ? &index_buffer_info : nullptr, major_mode_explicit);
      }
      if (!draw_succeeded) {
        auto vgt_output_path_cntl = parse_regs_->Get<xenos::reg::VGT_OUTPUT_PATH_CNTL>();
        auto vgt_hos_cntl = parse_regs_->Get<xenos::reg::VGT_HOS_CNTL>();
        auto rb_modecontrol = parse_regs_->Get<xenos::reg::RB_MODECONTROL>();
        REXGPU_ERROR(
            "{}({}, {}, {}) failed in the driver "
            "(major_mode={}, explicit_major={}, path_select={}, tess_mode={}, edram_mode={})",
            opcode_name, static_cast<u32>(vgt_draw_initiator.num_indices),
            static_cast<u32>(vgt_draw_initiator.prim_type),
            static_cast<u32>(vgt_draw_initiator.source_select),
            static_cast<u32>(vgt_draw_initiator.major_mode), static_cast<u32>(major_mode_explicit),
            static_cast<u32>(vgt_output_path_cntl.path_select),
            static_cast<u32>(vgt_hos_cntl.tess_mode), static_cast<u32>(rb_modecontrol.edram_mode));
      }
    }
  }

  // THP8 (a4fe91a1): the drain measurement's start, see g_last_draw_tick.
  if (GetXenosSettings().native_stats.Get()) {
    g_last_draw_tick = Clock::GetHostTickCount();
  }

  // Keep processing after a skipped draw, as ending the buffer early breaks the title more often.
  return true;
}

bool CommandProcessor::ExecutePacketType3_DRAW_INDX(memory::RingBuffer* reader, u32 packet,
                                                    u32 count) {
  u32 count_remaining = count;
  REX_ASSERT(count_remaining != 0);
  if (!count_remaining) {
    REXGPU_FAIL(false, "PM4_DRAW_INDX packet is too small to read the viz query token");
  }
  u32 viz_query_condition = reader->ReadAndSwap<u32>();
  --count_remaining;
  return ExecutePacketType3Draw(reader, packet, "PM4_DRAW_INDX", viz_query_condition,
                                count_remaining);
}

bool CommandProcessor::ExecutePacketType3_DRAW_INDX_2(memory::RingBuffer* reader, u32 packet,
                                                      u32 count) {
  return ExecutePacketType3Draw(reader, packet, "PM4_DRAW_INDX_2", 0, count);
}

bool CommandProcessor::ExecutePacketType3_SET_CONSTANT(memory::RingBuffer* reader,
                                                       [[maybe_unused]] u32 packet, u32 count) {
  u32 offset_type = reader->ReadAndSwap<u32>();
  u32 index = offset_type & 0x7FF;
  u32 type = (offset_type >> 16) & 0xFF;
  u32 count_registers = count - 1;
  switch (type) {
    case 0:
      WriteALURangeFromRing(reader, index, count_registers);
      break;
    case 1:
      WriteFetchRangeFromRing(reader, index, count_registers);
      break;
    case 2:
      WriteBoolRangeFromRing(reader, index, count_registers);
      break;
    case 3:
      WriteLoopRangeFromRing(reader, index, count_registers);
      break;
    case 4:
      WriteRegisterBlockRangeFromRing(reader, index, count_registers);
      break;
    default:
      REX_ASSERT_ALWAYS();
      reader->AdvanceRead((count - 1) * sizeof(u32));
      return true;
  }
  return true;
}

bool CommandProcessor::ExecutePacketType3_SET_CONSTANT2(memory::RingBuffer* reader,
                                                        [[maybe_unused]] u32 packet, u32 count) {
  u32 offset_type = reader->ReadAndSwap<u32>();
  u32 index = offset_type & 0xFFFF;
  WriteRegisterRangeFromRing(reader, index, count - 1);
  return true;
}

bool CommandProcessor::ExecutePacketType3_LOAD_ALU_CONSTANT(memory::RingBuffer* reader,
                                                            [[maybe_unused]] u32 packet,
                                                            [[maybe_unused]] u32 count) {
  u32 address = reader->ReadAndSwap<u32>();
  address &= 0x3FFFFFFF;
  u32 offset_type = reader->ReadAndSwap<u32>();
  u32 index = offset_type & 0x7FF;
  u32 size_dwords = reader->ReadAndSwap<u32>();
  size_dwords &= 0xFFF;
  u32 type = (offset_type >> 16) & 0xFF;
  u32* xlat_address =
      GetPhysicalForWrite<u32>(physical_memory_, address, size_dwords * sizeof(u32));
  if (!xlat_address) {
    return true;
  }
  switch (type) {
    case 0:
      WriteALURangeFromMem(index, xlat_address, size_dwords);
      break;
    case 1:
      WriteFetchRangeFromMem(index, xlat_address, size_dwords);
      break;
    case 2:
      WriteBoolRangeFromMem(index, xlat_address, size_dwords);
      break;
    case 3:
      WriteLoopRangeFromMem(index, xlat_address, size_dwords);
      break;
    case 4:
      WriteRegisterBlockRangeFromMem(index, xlat_address, size_dwords);
      break;
    default:
      REX_ASSERT_ALWAYS();
      return true;
  }
  return true;
}

bool CommandProcessor::ExecutePacketType3_SET_SHADER_CONSTANTS(memory::RingBuffer* reader,
                                                               [[maybe_unused]] u32 packet,
                                                               u32 count) {
  u32 offset_type = reader->ReadAndSwap<u32>();
  u32 index = offset_type & 0xFFFF;
  WriteRegisterRangeFromRing(reader, index, count - 1);
  return true;
}

bool CommandProcessor::ExecutePacketType3_IM_LOAD(memory::RingBuffer* reader,
                                                  [[maybe_unused]] u32 packet,
                                                  [[maybe_unused]] u32 count) {
  REX_PROFILE_SCOPE("gpu");

  u32 addr_type = reader->ReadAndSwap<u32>();
  auto shader_type = static_cast<xenos::ShaderType>(addr_type & 0x3);
  u32 addr = addr_type & ~0x3;
  u32 start_size = reader->ReadAndSwap<u32>();
  u32 start = start_size >> 16;
  u32 size_dwords = start_size & 0xFFFF;
  REX_ASSERT(start == 0);

  if (pipeline_enabled_) {
    // THP8 (5c9f4da3): LoadShader mutates the shader map IssueDraw reads, so it is ordered into
    // the stream and the issue stage keeps the active shader pointers.
    if (shader_type != xenos::ShaderType::kVertex && shader_type != xenos::ShaderType::kPixel) {
      REX_UNHANDLED_CASE(shader_type);
      return false;
    }
    pipeline_ring_.Reserve(cp_pipeline::kLoadShaderWords);
    pipeline_ring_.Put(cp_pipeline::kCmdLoadShader);
    pipeline_ring_.Put(static_cast<u32>(shader_type));
    pipeline_ring_.Put(addr);
    pipeline_ring_.Put(size_dwords);
    pipeline_ring_.Put(0);
    return true;
  }

  const u32* shader_ucode =
      GetPhysicalForRead<u32>(physical_memory_, addr, size_dwords * sizeof(u32));
  if (!shader_ucode) {
    return true;
  }
  auto shader = LoadShader(shader_type, addr, shader_ucode, size_dwords);
  switch (shader_type) {
    case xenos::ShaderType::kVertex:
      active_vertex_shader_ = shader;
      break;
    case xenos::ShaderType::kPixel:
      active_pixel_shader_ = shader;
      break;
    default:
      REX_UNHANDLED_CASE(shader_type);
      return false;
  }
  return true;
}

bool CommandProcessor::ExecutePacketType3_IM_LOAD_IMMEDIATE(memory::RingBuffer* reader,
                                                            [[maybe_unused]] u32 packet,
                                                            u32 count) {
  REX_PROFILE_SCOPE("gpu");

  u32 dword0 = reader->ReadAndSwap<u32>();
  u32 dword1 = reader->ReadAndSwap<u32>();
  auto shader_type = static_cast<xenos::ShaderType>(dword0);
  u32 start_size = dword1;
  u32 start = start_size >> 16;
  u32 size_dwords = start_size & 0xFFFF;
  REX_ASSERT(start == 0);
  REX_ASSERT(reader->GetReadCount() >= size_dwords * 4);
  REX_ASSERT(count - 2 >= size_dwords);
  if (pipeline_enabled_) {
    if (shader_type != xenos::ShaderType::kVertex && shader_type != xenos::ShaderType::kPixel) {
      REX_UNHANDLED_CASE(shader_type);
      return false;
    }
    // THP8 (5c9f4da3): the microcode lives in the command ring, which the guest may overwrite
    // once the read pointer passes it, so the dwords travel with the command.
    pipeline_ring_.Reserve(cp_pipeline::kLoadShaderWords + size_dwords);
    pipeline_ring_.Put(cp_pipeline::kCmdLoadShader);
    pipeline_ring_.Put(static_cast<u32>(shader_type));
    pipeline_ring_.Put(static_cast<u32>(reader->GetReadPtr()));
    pipeline_ring_.Put(size_dwords);
    pipeline_ring_.Put(1);
    pipeline_ring_.PutBlock(
        reinterpret_cast<const u32*>(reader->GetBuffer() + reader->GetReadOffset()), size_dwords);
    reader->AdvanceRead(size_dwords * sizeof(u32));
    return true;
  }
  auto shader = LoadShader(shader_type, static_cast<u32>(reader->GetReadPtr()),
                           reinterpret_cast<u32*>(reader->GetBuffer() + reader->GetReadOffset()),
                           size_dwords);
  switch (shader_type) {
    case xenos::ShaderType::kVertex:
      active_vertex_shader_ = shader;
      break;
    case xenos::ShaderType::kPixel:
      active_pixel_shader_ = shader;
      break;
    default:
      REX_UNHANDLED_CASE(shader_type);
      return false;
  }
  reader->AdvanceRead(size_dwords * sizeof(u32));
  return true;
}

bool CommandProcessor::ExecutePacketType3_INVALIDATE_STATE(memory::RingBuffer* reader,
                                                           [[maybe_unused]] u32 packet,
                                                           [[maybe_unused]] u32 count) {
  reader->ReadAndSwap<u32>();
  return true;
}

bool CommandProcessor::ExecutePacketType3_VIZ_QUERY(memory::RingBuffer* reader,
                                                    [[maybe_unused]] u32 packet, u32 count) {
  REX_ASSERT(count == 1);

  u32 dword0 = reader->ReadAndSwap<u32>();

  u32 id = dword0 & 0x3F;
  u32 end = dword0 & 0x100;
  if (!end) {
    WriteRegister(std::to_underlying(xenos::Register::VGT_EVENT_INITIATOR), VIZQUERY_START);
    REXGPU_TRACE("Begin viz query ID {:02X}", id);
  } else {
    WriteRegister(std::to_underlying(xenos::Register::VGT_EVENT_INITIATOR), VIZQUERY_END);
    REXGPU_TRACE("End viz query ID {:02X}", id);
    if (id < 32) {
      parse_regs_->values[std::to_underlying(xenos::Register::PA_SC_VIZ_QUERY_STATUS_0)] |=
          static_cast<u32>(1) << id;
    } else {
      parse_regs_->values[std::to_underlying(xenos::Register::PA_SC_VIZ_QUERY_STATUS_1)] |=
          static_cast<u32>(1) << (id - 32);
    }
  }

  return true;
}

}  // namespace rex::gpu
