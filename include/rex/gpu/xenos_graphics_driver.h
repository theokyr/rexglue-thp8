/**
 * @file        gpu/xenos_graphics_driver.h
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <memory>

#include <rex/gpu/graphics_driver.h>
#include <rex/gpu/native_guest_output.h>
#include <rex/gpu/presented_output.h>
#include <rex/types.h>

namespace rex::gpu {

class GuestGpuLifecycle;

/**
 * A Xenos GPU. It adds what the guest kernel needs beyond presenting. GraphicsSystem routes the
 * kernel's calls here only when the title requires the Xenos family.
 */
class IXenosGraphicsDriver : public IGraphicsDriver {
 public:
  IXenosGraphicsDriver* AsXenos() final { return this; }

  /**
   * Starts reading commands from the guest ring buffer. Guest thread.
   *
   * @param size_log2 Log2 of its size in quadwords.
   */
  virtual void InitializeRingBuffer(u32 address, u32 size_log2) = 0;

  /**
   * Writes the ring's read pointer to guest memory as commands complete. Guest thread.
   *
   * @param address Guest physical address to write it to.
   * @param block_size_log2 Log2 of the quadwords between writes.
   */
  virtual void EnableReadPointerWriteBack(u32 address, u32 block_size_log2) = 0;

  /** Reads a GPU register for the guest. Any guest thread. */
  virtual u32 ReadRegister(u32 index) = 0;

  /** Writes a GPU register for the guest. Any guest thread. */
  virtual void WriteRegister(u32 index, u32 value) = 0;

  /**
   * THP8: hands the driver the strict shader pack lifecycle before AttachTitle. A driver that
   * ignores it never latches a strict failure.
   */
  virtual void SetGuestGpuLifecycle(std::shared_ptr<GuestGpuLifecycle> lifecycle) {
    (void)lifecycle;
  }

  /** THP8: the native guest output probe of IGraphicsSystem::SetNativeGuestOutputProbe. */
  virtual void SetNativeGuestOutputProbe(NativeGuestOutputProbe probe, void* user_data) {
    (void)probe;
    (void)user_data;
  }

  /** THP8: IGraphicsSystem::GetPresentedGeometry for this driver's presenter. */
  virtual bool GetPresentedGeometry(PresentedGeometry& out) const {
    out = {};
    return false;
  }
};

}  // namespace rex::gpu
