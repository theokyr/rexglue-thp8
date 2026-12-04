/**
 * @file        rex/crypto/sha256.h
 * @brief       SHA-256 of a byte string or a file, as lowercase hex (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <filesystem>
#include <string>
#include <string_view>

#include <rex/platform.h>

namespace rex::crypto {

/** Returns the SHA-256 of data as 64 lowercase hex digits. */
REX_API std::string sha256(std::string_view data);

/** Returns the SHA-256 of a file as 64 lowercase hex digits, or empty when it cannot be read. */
REX_API std::string sha256_file(const std::filesystem::path& path);

}  // namespace rex::crypto
