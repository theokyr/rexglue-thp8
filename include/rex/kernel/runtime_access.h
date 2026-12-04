/**
 * @file        kernel/runtime_access.h
 * @brief       Public accessors for the guest address space and the function dispatcher of a title
 *              runtime (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <rex/platform.h>

namespace rex::kernel {

class FunctionDispatcher;
class GuestAddressSpace;
class TitleRuntime;

/**
 * Returns the guest address space of a loaded title runtime: host translation of guest addresses,
 * the heaps and the system heap. A project that reads or writes guest memory from host code it
 * links into the title (replacement hooks, a native renderer reading guest buffers) uses it where
 * TitleRuntime::GetGuestMemory's checked copies are too slow.
 *
 * Valid between TitleRuntime::Load and TitleRuntime::Unload.
 *
 * @param runtime The title runtime.
 * @return The address space the runtime maps the title into.
 */
REX_KERNEL_API GuestAddressSpace& GetAddressSpace(TitleRuntime& runtime);

/**
 * Returns the function dispatcher of a loaded title runtime: the guest function table, Execute and
 * ExecuteInterrupt. A project that calls guest code from a host thread, delivers interrupts itself
 * or swaps a function table slot at run time uses it.
 *
 * Valid between TitleRuntime::Load and TitleRuntime::Unload.
 *
 * @param runtime The title runtime.
 * @return The dispatcher of the runtime's guest functions.
 */
REX_KERNEL_API FunctionDispatcher& GetFunctionDispatcher(TitleRuntime& runtime);

}  // namespace rex::kernel
