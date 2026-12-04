/**
 * @file        kernel/xma/xma_tap.h
 * @brief       THP8 diagnostic tap of the XMA decoder and the render driver client (off by default)
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 *
 * Scope "apu.xma_tap". With dir set, rexkernel writes xma-events.csv (kicks, locks, clears, every
 * context Work with its output ring offsets, decode errors, the render client callback and each
 * frame the title submits) and, with pcm on, xma-<ctx>-<n>.wav: the PCM each XMA context wrote into
 * the title's output ring (s16, the context's own rate and channel count; n advances when the
 * context is released, cleared or changes format).
 */

#pragma once

#include <rex/setting.h>
#include <rex/types.h>

#include "apu/audio_tap.h"

namespace rex::kernel {

class XmaTapSettings final : public SettingOwner {
 public:
  XmaTapSettings() : SettingOwner("apu.xma_tap") {}
  REX_SETTING(std::string, dir, "", "Directory for the diagnostic XMA tap, empty is off",
              kStartupOnly);
  REX_SETTING(bool, pcm, true, "Also write each XMA context's decoded PCM", kStartupOnly);
  REX_SETTING(f64, max_seconds, 900.0, "Longest WAV the tap writes, in seconds", Range{1.0, 7200.0},
              kStartupOnly);
};

XmaTapSettings& GetXmaTapSettings();

struct KernelTapTag {};
using XmaTap = rex::thp8tap::Tap<KernelTapTag>;

inline constexpr const char* kXmaTapLegend =
    "kick/lock/clear/release: id=context | work: id=context a=blocks written b=output write offset "
    "after c=output read offset d=error_status | in: id=context a=input read offset (bits) b=current "
    "buffer c=buffer0 valid d=buffer1 valid (before Work) | xma_err: id=context a=code (1 send 2 "
    "receive 3 invalid packet 4 no bits 5 zero output blocks) | cb: id=client a=callback us | "
    "gsubmit: id=client";

}  // namespace rex::kernel
