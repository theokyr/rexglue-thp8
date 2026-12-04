/**
 * @file        base/log_sink_posix.cpp
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include <fcntl.h>
#include <pthread.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include <spdlog/common.h>
#include <spdlog/details/log_msg.h>
#include <spdlog/pattern_formatter.h>
#include <spdlog/sinks/sink.h>

#include "base/logger.h"

namespace rex::log {

namespace {

// THP8 (log.file_async): the log file behind a writer thread. See MakeAsyncFileSink.
class AsyncFileSink final : public spdlog::sinks::sink {
 public:
  explicit AsyncFileSink(const std::filesystem::path& path)
      : formatter_(std::make_unique<spdlog::pattern_formatter>()) {
    fd_ = ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    if (fd_ < 0) {
      throw spdlog::spdlog_ex("Failed opening file " + path.string() + " for writing", errno);
    }
#if defined(__APPLE__)
    // Darwin names only the calling thread.
    writer_ = std::thread([this] {
      pthread_setname_np("rex-logwrite");
      Run();
    });
#else
    writer_ = std::thread([this] { Run(); });
    pthread_setname_np(writer_.native_handle(), "rex-logwrite");
#endif
  }
  ~AsyncFileSink() override {
    {
      std::lock_guard lock(mutex_);
      stop_ = true;
    }
    wake_.notify_all();
    if (writer_.joinable()) {
      writer_.join();
    }
    Drain();
    ::close(fd_);
  }
  AsyncFileSink(const AsyncFileSink&) = delete;
  AsyncFileSink& operator=(const AsyncFileSink&) = delete;

  void log(const spdlog::details::log_msg& msg) override {
    spdlog::memory_buf_t formatted;
    std::lock_guard lock(mutex_);
    formatter_->format(msg, formatted);
    pending_.append(formatted.data(), formatted.size());
    last_level_ = msg.level;
    if (pending_.size() >= kWakeBytes) {
      wake_.notify_one();
    }
  }
  void flush() override {
    std::unique_lock lock(mutex_);
    if (last_level_ >= spdlog::level::err) {
      DrainLocked(lock);
      return;
    }
    flush_requested_ = true;
    wake_.notify_one();
  }
  void set_pattern(const std::string& pattern) override {
    std::lock_guard lock(mutex_);
    formatter_ = std::make_unique<spdlog::pattern_formatter>(pattern);
  }
  void set_formatter(std::unique_ptr<spdlog::formatter> sink_formatter) override {
    std::lock_guard lock(mutex_);
    formatter_ = std::move(sink_formatter);
  }
  void Drain() {
    std::unique_lock lock(mutex_);
    DrainLocked(lock);
  }

 private:
  static constexpr size_t kWakeBytes = size_t{64} << 10;

  static void WriteAll(int fd, const char* data, size_t size) {
    while (size != 0) {
      const ssize_t n = ::write(fd, data, size);
      if (n < 0) {
        if (errno == EINTR) {
          continue;
        }
        return;
      }
      data += n;
      size -= static_cast<size_t>(n);
    }
  }
  // Waits for a batch the writer has in flight, so the file keeps the order lines were logged in.
  void DrainLocked(std::unique_lock<std::mutex>& lock) {
    idle_.wait(lock, [this] { return !writing_; });
    WriteAll(fd_, pending_.data(), pending_.size());
    pending_.clear();
  }
  void Run() {
    std::string out;
    std::unique_lock lock(mutex_);
    while (!stop_) {
      wake_.wait_for(lock, std::chrono::milliseconds(250),
                     [this] { return stop_ || flush_requested_ || pending_.size() >= kWakeBytes; });
      flush_requested_ = false;
      if (pending_.empty()) {
        continue;
      }
      out.clear();
      out.swap(pending_);
      writing_ = true;
      lock.unlock();
      WriteAll(fd_, out.data(), out.size());
      lock.lock();
      writing_ = false;
      idle_.notify_all();
    }
  }

  std::mutex mutex_;
  std::condition_variable wake_;
  std::condition_variable idle_;
  std::unique_ptr<spdlog::formatter> formatter_;
  std::string pending_;
  spdlog::level::level_enum last_level_ = spdlog::level::trace;
  bool flush_requested_ = false;
  bool writing_ = false;
  bool stop_ = false;
  int fd_ = -1;
  std::thread writer_;
};

}  // namespace

std::shared_ptr<spdlog::sinks::sink> MakeAsyncFileSink(const std::filesystem::path& path) {
  return std::make_shared<AsyncFileSink>(path);
}

void DrainAsyncFileSink(spdlog::sinks::sink* sink) {
  if (auto* async = dynamic_cast<AsyncFileSink*>(sink)) {
    async->Drain();
  }
}

std::tm ToLocalTime(std::time_t time) {
  std::tm local{};
  localtime_r(&time, &local);
  return local;
}

int OpenCrashFile(const std::filesystem::path& path) {
  return open(path.c_str(), O_WRONLY | O_APPEND | O_CLOEXEC);
}

void CloseCrashFile(int fd) {
  if (fd >= 0) {
    close(fd);
  }
}

}  // namespace rex::log
