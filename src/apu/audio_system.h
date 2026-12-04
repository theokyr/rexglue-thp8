/**
 * @file        apu/audio_system.h
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <memory>

#include <rex/apu/audio_driver.h>
#include <rex/apu/audio_system.h>

#include <rex/logging/log_category.h>

REXLOG_TABLE(kAudioLog, apu)

namespace rex::apu {

/**
 * THP8 diagnostic tap of the mix (scope "apu.tap", off by default). With dir set, the mix writes
 * output.wav (the exact interleaved float samples handed to the device, at the device's channel
 * count), stream-<n>.wav (each render client's submitted frames, 6 channels, before the mix) and
 * apu-events.csv (pull, mix, submit, device events) into that directory.
 */
class AudioTapSettings final : public SettingOwner {
 public:
  AudioTapSettings() : SettingOwner("apu.tap") {}
  REX_SETTING(std::string, dir, "", "Directory for the diagnostic audio tap, empty is off",
              kStartupOnly);
  REX_SETTING(f64, max_seconds, 900.0, "Longest WAV the tap writes, in seconds", Range{1.0, 7200.0},
              kStartupOnly);
  REX_SETTING(bool, streams, true, "Also write each render client's frames before the mix",
              kStartupOnly);
};

AudioTapSettings& GetAudioTapSettings();

/** Mixes the open streams and feeds the device. The app starts and stops it. */
class AudioSystem final : public rex::apu::IAudioSystem {
 public:
  AudioSystem();
  ~AudioSystem() override;

  rex::apu::AudioSettings& GetSettings() override { return settings_; }
  [[nodiscard]] Result<rex::apu::AudioStreamID> OpenStream(
      MoveOnlyFunction<void()> on_frame_played) override;
  void CloseStream(rex::apu::AudioStreamID stream) override;
  [[nodiscard]] Result<void> Submit(rex::apu::AudioStreamID stream,
                                    rex::apu::AudioFrame frame) override;
  u32 GetOutputChannels() const override;
  rex::apu::AudioStats GetStats() const override;
  void SetFocused(bool focused) override;

  /**
   * Starts the mix thread.
   *
   * @param driver The device, or null to run the mix on a timer.
   * @return Success, or the reason the mix cannot start.
   */
  [[nodiscard]] Result<void> Start(rex::apu::IAudioDriver* driver);

  /** Stops the mix and closes the device. */
  void Stop();

 private:
  rex::apu::AudioSettings settings_;
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace rex::apu
