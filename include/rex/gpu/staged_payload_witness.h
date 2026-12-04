/**
 * @file        rex/gpu/staged_payload_witness.h
 * @brief       Staged vertex payload witness (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <cstdint>
#include <cstring>
#include <limits>

namespace rex::gpu {

// CP-thread-confined evidence copied from already-filled staging mappings.
// The caller owns mapping validity, serializes Begin/Observe/Finish, and resets
// or rearms at each draw boundary. This class never accesses guest memory.
class StagedPayloadWitness {
 public:
  static constexpr uint32_t kMaxBytes = 144;
  static constexpr uint32_t kSharedBufferBound = 0x20000000;

  struct Snapshot {
    uint32_t base = 0, size = 0;
    uint64_t arm_serial = 0, write_seq = 0;
    uint8_t bytes[kMaxBytes]{};
  };

  bool Arm(uint32_t base, uint32_t size, uint64_t serial) noexcept {
    Reset();
    if (!serial || !size || size > kMaxBytes || !RangeValid(base, size))
      return false;
    base_ = base;
    size_ = size;
    serial_ = serial;
    return true;
  }

  void Reset() noexcept {
    base_ = size_ = 0;
    serial_ = 0;
    published_ = {};
    published_valid_ = false;
    pending_ = {};
    std::memset(coverage_, 0, sizeof(coverage_));
    in_upload_ = touched_ = invalid_ = false;
  }

  void BeginUpload() noexcept {
    // A missing Finish cannot leave a previously touched candidate valid.
    // ObserveCopy already invalidated it on the first overlap.
    pending_ = {};
    std::memset(coverage_, 0, sizeof(coverage_));
    touched_ = invalid_ = false;
    in_upload_ = true;
  }

  void ObserveCopy(uint32_t destination, const void* staged, uint32_t length) noexcept {
    if (!length)
      return;
    if (!in_upload_ || !staged || !RangeValid(destination, length) ||
        reinterpret_cast<uintptr_t>(staged) > std::numeric_limits<uintptr_t>::max() - length) {
      InvalidateUpload();
      return;
    }
    if (!armed() || invalid_)
      return;
    const uint32_t end = destination + length;
    const uint32_t armed_end = base_ + size_;
    const uint32_t first = destination > base_ ? destination : base_;
    const uint32_t last = end < armed_end ? end : armed_end;
    if (first >= last)
      return;
    touched_ = true;
    published_valid_ = false;
    const auto* source = static_cast<const uint8_t*>(staged);
    const uint32_t offset = first - base_;
    const uint32_t count = last - first;
    std::memcpy(pending_.bytes + offset, source + (first - destination), count);
    for (uint32_t i = offset; i < offset + count; ++i)
      coverage_[i] = true;
  }

  void FinishUpload(bool success, uint64_t final_write_seq) noexcept {
    if (!in_upload_) {
      InvalidateUpload();
      return;
    }
    in_upload_ = false;
    if (invalid_)
      return;
    if (!touched_)
      return;
    if (!success || !final_write_seq)
      return;
    for (uint32_t i = 0; i < size_; ++i)
      if (!coverage_[i])
        return;
    pending_.base = base_;
    pending_.size = size_;
    pending_.arm_serial = serial_;
    pending_.write_seq = final_write_seq;
    published_ = pending_;
    published_valid_ = true;
  }

  bool Read(uint32_t base, uint32_t size, uint64_t arm_serial, uint64_t current_write_seq,
            Snapshot* out) const noexcept {
    if (!out)
      return false;
    *out = {};
    if (!published_valid_ || !armed() || base != base_ || size != size_ || arm_serial != serial_ ||
        current_write_seq != published_.write_seq)
      return false;
    *out = published_;
    return true;
  }

  bool armed() const noexcept { return serial_ != 0; }
  uint32_t base() const noexcept { return base_; }
  uint32_t size() const noexcept { return size_; }

 private:
  static bool RangeValid(uint32_t base, uint32_t size) noexcept {
    return base <= kSharedBufferBound && size <= kSharedBufferBound - base;
  }
  void InvalidateUpload() noexcept {
    invalid_ = true;
    published_valid_ = false;
  }

  uint32_t base_ = 0, size_ = 0;
  uint64_t serial_ = 0;
  Snapshot published_{}, pending_{};
  bool coverage_[kMaxBytes]{};
  bool published_valid_ = false, in_upload_ = false;
  bool touched_ = false, invalid_ = false;
};

}  // namespace rex::gpu
