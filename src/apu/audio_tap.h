/**
 * @file        apu/audio_tap.h
 * @brief       THP8 diagnostic audio tap: WAV files and an event CSV, written off the audio threads
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 *
 * Header only, so rexapu (the mix and the device feed) and rexkernel (XMA contexts, the render driver
 * client) each carry their own instance without a new exported symbol. Off by default: every hook
 * tests one relaxed atomic load and returns. When on, a hook copies its samples or its event line into
 * a buffer under a mutex; a writer thread drains the buffers to disk every 100 ms and rewrites each WAV
 * header, so a run that is killed keeps a playable file.
 *
 * Event CSV columns: t_us (steady clock, microseconds since the tap opened), event, id, a, b, c, d.
 * The meaning of id / a..d is per event and is listed in the header line comments the tap writes first.
 */

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace rex::thp8tap {

/** One instance per Tag: rexapu and rexkernel use different tags, so the two libraries never share
 * a tap through ELF symbol interposition of an inline function's static. */
template <typename Tag>
class Tap {
 public:
  enum class SampleFormat : uint16_t { kFloat32 = 3, kInt16 = 1 };

  static Tap& Instance() {
    static Tap tap;
    return tap;
  }

  /** Opens the tap in `dir` (created). `max_seconds` caps every WAV (0 = no cap). Idempotent. */
  void Open(const std::string& dir, const char* events_name, const char* legend, double max_seconds) {
    std::lock_guard lock(mutex_);
    if (open_.load(std::memory_order_relaxed) || dir.empty()) {
      return;
    }
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    dir_ = dir;
    max_seconds_ = max_seconds;
    events_ = std::fopen((dir_ + "/" + events_name).c_str(), "wb");
    if (events_) {
      std::fprintf(events_, "# %s\n", legend);
      std::fputs("t_us,event,id,a,b,c,d\n", events_);
    }
    epoch_ = std::chrono::steady_clock::now();
    stop_ = false;
    writer_ = std::thread([this] { WriterMain(); });
    open_.store(true, std::memory_order_release);
  }

  bool IsOpen() const { return open_.load(std::memory_order_relaxed); }

  int64_t NowUs() const {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() -
                                                                 epoch_)
        .count();
  }

  void Event(const char* name, int64_t id, double a = 0, double b = 0, double c = 0, double d = 0) {
    if (!IsOpen()) {
      return;
    }
    char line[192];
    const int n = std::snprintf(line, sizeof(line), "%lld,%s,%lld,%.9g,%.9g,%.9g,%.9g\n",
                                static_cast<long long>(NowUs()), name, static_cast<long long>(id), a,
                                b, c, d);
    std::lock_guard lock(mutex_);
    event_buf_.append(line, n > 0 ? static_cast<size_t>(n) : 0);
  }

  /** Appends interleaved samples to <dir>/<name>.wav; the first call fixes the file's format. */
  void Samples(const std::string& name, const void* data, size_t frames, uint16_t channels,
               uint32_t rate, SampleFormat format) {
    if (!IsOpen() || frames == 0) {
      return;
    }
    const size_t bytes = frames * channels * (format == SampleFormat::kFloat32 ? 4 : 2);
    std::lock_guard lock(mutex_);
    auto& w = wavs_[name];
    if (!w) {
      w = std::make_unique<Wav>();
      w->channels = channels;
      w->rate = rate;
      w->format = format;
      w->path = dir_ + "/" + name + ".wav";
    }
    if (w->channels != channels || w->rate != rate || w->format != format) {
      return;  // the caller names a new file for a new format
    }
    const uint64_t cap = max_seconds_ > 0 ? static_cast<uint64_t>(max_seconds_ * rate) : 0;
    if (cap && w->frames_total + frames > cap) {
      return;
    }
    const auto* p = static_cast<const uint8_t*>(data);
    w->pending.insert(w->pending.end(), p, p + bytes);
    w->frames_total += frames;
  }

  void Close() {
    {
      std::lock_guard lock(mutex_);
      if (!open_.load(std::memory_order_relaxed)) {
        return;
      }
      open_.store(false, std::memory_order_release);
      stop_ = true;
    }
    wake_.notify_all();
    if (writer_.joinable()) {
      writer_.join();
    }
    Flush();
    std::lock_guard lock(mutex_);
    for (auto& [_, w] : wavs_) {
      if (w->file) {
        std::fclose(w->file);
        w->file = nullptr;
      }
    }
    if (events_) {
      std::fclose(events_);
      events_ = nullptr;
    }
  }

  ~Tap() { Close(); }
  Tap() = default;

 private:
  struct Wav {
    std::string path;
    FILE* file = nullptr;
    uint16_t channels = 0;
    uint32_t rate = 0;
    SampleFormat format = SampleFormat::kFloat32;
    uint64_t frames_total = 0;
    uint64_t bytes_written = 0;
    std::vector<uint8_t> pending;
  };

  static void Put32(uint8_t* p, uint32_t v) { std::memcpy(p, &v, 4); }
  static void Put16(uint8_t* p, uint16_t v) { std::memcpy(p, &v, 2); }

  static void WriteHeader(Wav& w) {
    uint8_t h[44];
    const uint16_t bits = w.format == SampleFormat::kFloat32 ? 32 : 16;
    const uint16_t block = static_cast<uint16_t>(w.channels * bits / 8);
    const uint32_t data = static_cast<uint32_t>(std::min<uint64_t>(w.bytes_written, 0xFFFFFFF0u));
    std::memcpy(h, "RIFF", 4);
    Put32(h + 4, 36 + data);
    std::memcpy(h + 8, "WAVEfmt ", 8);
    Put32(h + 16, 16);
    Put16(h + 20, static_cast<uint16_t>(w.format));
    Put16(h + 22, w.channels);
    Put32(h + 24, w.rate);
    Put32(h + 28, w.rate * block);
    Put16(h + 32, block);
    Put16(h + 34, bits);
    std::memcpy(h + 36, "data", 4);
    Put32(h + 40, data);
    std::fseek(w.file, 0, SEEK_SET);
    std::fwrite(h, 1, sizeof(h), w.file);
    std::fseek(w.file, 0, SEEK_END);
  }

  void Flush() {
    std::string events;
    std::vector<std::pair<Wav*, std::vector<uint8_t>>> chunks;
    {
      std::lock_guard lock(mutex_);
      events.swap(event_buf_);
      for (auto& [_, w] : wavs_) {
        if (!w->pending.empty()) {
          chunks.emplace_back(w.get(), std::move(w->pending));
          w->pending.clear();
        }
      }
    }
    // Only this thread (or Close after the writer joined) touches the FILE handles.
    if (events_ && !events.empty()) {
      std::fwrite(events.data(), 1, events.size(), events_);
      std::fflush(events_);
    }
    for (auto& [w, bytes] : chunks) {
      if (!w->file) {
        w->file = std::fopen(w->path.c_str(), "w+b");
        if (!w->file) {
          continue;
        }
        WriteHeader(*w);
      }
      std::fwrite(bytes.data(), 1, bytes.size(), w->file);
      w->bytes_written += bytes.size();
      WriteHeader(*w);
      std::fflush(w->file);
    }
  }

  void WriterMain() {
    std::unique_lock lock(mutex_);
    while (!stop_) {
      wake_.wait_for(lock, std::chrono::milliseconds(100), [this] { return stop_; });
      lock.unlock();
      Flush();
      lock.lock();
    }
  }

  std::atomic<bool> open_{false};
  std::mutex mutex_;
  std::condition_variable wake_;
  bool stop_ = false;
  std::thread writer_;
  std::string dir_;
  double max_seconds_ = 0;
  FILE* events_ = nullptr;
  std::string event_buf_;
  std::map<std::string, std::unique_ptr<Wav>> wavs_;
  std::chrono::steady_clock::time_point epoch_ = std::chrono::steady_clock::now();
};

}  // namespace rex::thp8tap
